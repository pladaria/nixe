//! Canonical storage families for physically identical native subresources.
//! Resolve the family before allocating a larger representation, then move
//! the existing logical views to that storage. Incompatible layouts retain
//! independent storage and use the alias-copy path.
//! https://github.com/zortos293/Lichii/blob/d17f0eee8befc4de714c16dcd47c9aa1fdbd941b/src/video_core/texture_cache/texture_cache.h#L4730-L4794
use super::aliases::{same_backing, same_storage};
use super::*;
use nixe_gpu::physical::WriteDomain;
use smallvec::SmallVec;

struct JoinSource {
    image: ImageId,
    base: [u32; 2],
    planes: SmallVec<[usize; 8]>,
}

impl Residency<'_> {
    /// Construct a migration plan from the immutable physical footprints,
    /// not from previously established (potentially partial) alias copies.
    fn canonical_sources(
        &self,
        registration: &texture_cache::ImageRegistration,
        geometry: &[Arc<Footprint>],
        planes: &[ImagePlane],
    ) -> SmallVec<[JoinSource; 8]> {
        let info = &registration.info;
        let fully_mapped = |geometry: &[Arc<Footprint>]| {
            geometry.first().is_some_and(|plane| {
                let mapping = plane.mapping();
                mapping.spans().iter().map(|span| span.bytes).sum::<u64>() == mapping.bytes()
            })
        };
        if registration.address_space == crate::native::NVN_IMAGE_SPACE_ID
            || !matches!(
                info.layout.storage,
                nixe_gpu::ImageStorage::BlockLinearAmpere { .. }
            )
            || !matches!(
                info.description.dimension(),
                nixe_gpu::ImageDimension::Two | nixe_gpu::ImageDimension::Cube
            )
            || info.description.samples() != nixe_gpu::SampleCount::One
            || info.sparse
            || info.description.format().block_extent() != [1, 1]
            || planes.len() < 2
            || self.resolution().active
            || !fully_mapped(geometry)
        {
            return SmallVec::new();
        }
        let parent = texture_cache::CachedImage::new(
            info.clone(),
            registration.address_space,
            registration.cpu_address,
        );
        let mut seen = SmallVec::<[ImageId; 32]>::new();
        let mut result = SmallVec::new();
        for &(address, bytes) in &registration.maps {
            for page in address >> 20..=(address + bytes - 1) >> 20 {
                let Some(ids) = self.texture_cache.image_pages.get(&page) else {
                    continue;
                };
                for &image in ids {
                    if seen.contains(&image) {
                        continue;
                    }
                    seen.push(image);
                    let source = self.texture_cache.get(image);
                    let Some(child) = &source.cached else {
                        continue;
                    };
                    if child.address_space != registration.address_space
                        || child.remapped
                        || child.info.sparse
                        || child.info.description.format() != info.description.format()
                        || child.info.packing != info.packing
                        || child.info.sample_grid != info.sample_grid
                        || source.planes.len() >= planes.len()
                        || source.rescaled
                        || source.scaled.is_some()
                        || source.decoded.is_some()
                        || source.sparse.is_some()
                        || source.dma.pending()
                        || source.dma.mixed_authority
                        || (source.gpu_modified && (!source.current() || !source.initialized))
                        || !fully_mapped(&source.contents.geometry)
                    {
                        continue;
                    }
                    let Some((base, _)) = parent.base(&child.info, None) else {
                        continue;
                    };
                    let mut matched = SmallVec::new();
                    for (plane, footprint) in source.planes.iter().zip(&source.contents.geometry) {
                        let Some(index) = planes.iter().position(|dst| {
                            dst.mip_level == plane.mip_level + base[0]
                                && dst.array_layer == plane.array_layer + base[1]
                                && dst.aspect == plane.aspect
                                && dst.extent == plane.extent
                                && dst.block_extent == plane.block_extent
                                && dst.bytes_per_block == plane.bytes_per_block
                        }) else {
                            break;
                        };
                        let target = &geometry[index];
                        let (WriteDomain::Image(a), WriteDomain::Image(b)) =
                            (target.domain(), footprint.domain())
                        else {
                            unreachable!("image footprint");
                        };
                        if !same_storage(a, b)
                            || a.columns != b.columns
                            || a.rows != b.rows
                            || a.depth_slice != b.depth_slice
                            || (target.bounds().end - target.bounds().start)
                                != (footprint.bounds().end - footprint.bounds().start)
                            || !same_backing(target, footprint)
                        {
                            break;
                        }
                        matched.push(index);
                    }
                    if matched.len() == source.planes.len() {
                        result.push(JoinSource {
                            image,
                            base,
                            planes: matched,
                        });
                    }
                }
            }
        }
        result
    }

    pub(in crate::residency) fn insert_canonical_image(
        &mut self,
        geometry: Vec<Arc<Footprint>>,
        description: NativeImageDescription,
        planes: Vec<ImagePlane>,
        mut registration: texture_cache::ImageRegistration,
    ) -> Result<ImageId, VulkanError> {
        let sources = self.canonical_sources(&registration, &geometry, &planes);
        // Storage-image use forbids changing the guest coordinate grid. The
        // canonical parent inherits that requirement from every joined view.
        registration.info.storage |= sources.iter().any(|source| {
            self.texture_cache
                .get(source.image)
                .cached
                .as_ref()
                .unwrap()
                .storage_access()
        });
        let retained = self.runtime.constructing.len();
        self.runtime
            .constructing
            .extend(sources.iter().map(|s| Resource::Image(s.image)));
        let result = (|| {
            // Resolve the old producers before registering the new target.
            // Otherwise the new alias graph could feed an uninitialized image
            // back into a source during its refresh.
            for source in &sources {
                if !self.texture_cache.get(source.image).aliases_current {
                    self.prepare_image(source.image, false, false)?;
                }
            }
            let target = self.image_for(geometry, description, planes, Some(registration))?;
            if sources.is_empty() {
                return Ok(target);
            }
            self.runtime.constructing.push(Resource::Image(target));
            self.import_canonical_contents(target, &sources)?;
            self.migrate_canonical_views(target, &sources)?;
            Ok(target)
        })();
        self.runtime.constructing.truncate(retained);
        result
    }

    fn import_canonical_contents(
        &mut self,
        target: ImageId,
        sources: &[JoinSource],
    ) -> Result<(), VulkanError> {
        let entry = self.texture_cache.get(target);
        let mut covered = vec![false; entry.planes.len()];
        for source in sources {
            let child = self.texture_cache.get(source.image);
            if child.gpu_modified && child.current() && child.initialized && child.aliases_current {
                for &index in &source.planes {
                    covered[index] = true;
                }
            }
        }
        if !sources
            .iter()
            .any(|s| self.texture_cache.get(s.image).gpu_modified)
        {
            // The old views have no device-only contents; defer upload until
            // the first actual consumer of the new image.
            return Ok(());
        }
        let mut geometry = Vec::new();
        let mut planes = Vec::new();
        let mut inputs = Vec::new();
        for ((plane, footprint), covered) in entry
            .planes
            .iter()
            .zip(&entry.contents.geometry)
            .zip(covered)
        {
            if covered {
                self.runtime.statistics.canonical_join_avoided_upload_planes += 1;
                self.runtime.statistics.canonical_join_avoided_upload_bytes +=
                    plane.end().expect("validated image plane") - plane.offset;
            } else {
                footprint.observed_pages(footprint.mapping(), &mut inputs)?;
                geometry.push(Arc::clone(footprint));
                planes.push(*plane);
            }
        }
        self.texture_cache.track_image_cpu(target)?;
        if !planes.is_empty() {
            let inputs = nixe_gpu::physical::pin_selected_pages(inputs)?;
            self.upload_cpu_image(target, &geometry, &planes, &inputs)?;
        }
        // The omitted subresources are imported in modification order by the
        // alias graph. The compatible source edges are removed immediately
        // afterwards; all future accesses refer to the same native storage.
        self.texture_cache.images[target].synchronized = true;
        self.prepare_image(target, false, false)
    }

    fn migrate_canonical_views(
        &mut self,
        target: ImageId,
        sources: &[JoinSource],
    ) -> Result<(), VulkanError> {
        let mut moved = SmallVec::<[ImageViewId; 32]>::new();
        for source in sources {
            let views = std::mem::take(&mut self.texture_cache.images[source.image].views);
            let mut retired = Vec::with_capacity(views.len());
            for view in views {
                let old = &self.texture_cache.views[view];
                let mut description = old.description;
                description.base_mip += source.base[0];
                description.base_layer += source.base[1];
                let mut replacement = self.create_image_view(target, description)?;
                // Alternate storage format views are logical IDs too; they
                // are all migrated as members of this image family.
                replacement.storage_views = self.texture_cache.views[view].storage_views;
                replacement.downloaded |= self.texture_cache.views[view].downloaded;
                let old = std::mem::replace(&mut self.texture_cache.views[view], replacement);
                retired.push(old.native);
                self.texture_cache.images[target].views.push(view);
                moved.push(view);
            }
            // Prepared bindings retain logical views, not an immutable
            // backing. Transfer their construction pins to the new owner;
            // invalidate_image_views below restarts descriptor/target
            // preparation before any subsequent draw or dispatch records.
            // Previously submitted uses keep the old native storage alive
            // through its retirement tick.
            // https://github.com/zortos293/Lichii/blob/d17f0eee8befc4de714c16dcd47c9aa1fdbd941b/src/video_core/texture_cache/texture_cache.h#L5054-L5080
            for pin in &mut self.runtime.constructing {
                if *pin == Resource::Image(source.image) {
                    *pin = Resource::Image(target);
                }
            }
            self.texture_cache
                .retire_image_storage(source.image, retired);
            self.runtime.statistics.canonical_joined_images += 1;
        }
        self.texture_cache.invalidate_image_views(&moved);
        self.texture_cache.remove_framebuffers(&moved);
        self.texture_cache.binding_revision += 1;
        self.runtime.statistics.canonical_rebound_views += moved.len() as u64;
        Ok(())
    }
}
