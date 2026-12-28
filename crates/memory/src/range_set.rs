//! Sorted disjoint byte ranges. Merge or erase a complete run in one operation.
//! https://github.com/zortos293/Lichii/blob/d17f0eee8befc4de714c16dcd47c9aa1fdbd941b/src/common/range_sets.inc
#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub struct RangeSet {
    // Half-open intervals, ordered, disjoint and nonadjacent. Both endpoints
    // are strictly increasing, so we can binary-search either one.
    ranges: Vec<(u64, u64)>,
}

impl RangeSet {
    pub fn from_range(start: u64, bytes: u64) -> Self {
        let mut result = Self::default();
        result.insert(start, bytes);
        result
    }

    pub fn is_empty(&self) -> bool {
        self.ranges.is_empty()
    }

    pub fn clear(&mut self) {
        self.ranges.clear();
    }

    pub fn iter(&self) -> impl Iterator<Item = (u64, u64)> + Clone + '_ {
        self.ranges.iter().map(|&(s, e)| (s, e - s))
    }

    fn ending_after(&self, start: u64) -> &[(u64, u64)] {
        &self.ranges[self.ranges.partition_point(|&(_, end)| end <= start)..]
    }

    pub fn contains(&self, start: u64, bytes: u64) -> bool {
        bytes == 0
            || self
                .ending_after(start)
                .first()
                .is_some_and(|&(s, e)| s <= start && e >= start + bytes)
    }

    pub fn intersects(&self, start: u64, bytes: u64) -> bool {
        bytes != 0
            && self
                .ending_after(start)
                .first()
                .is_some_and(|&(s, _)| s < start + bytes)
    }

    pub fn intersections(&self, start: u64, bytes: u64) -> impl Iterator<Item = (u64, u64)> + '_ {
        let end = start + bytes;
        self.ending_after(start)
            .iter()
            .take_while(move |&&(s, _)| bytes != 0 && s < end)
            .map(move |&(s, e)| {
                let begin = start.max(s);
                (begin, end.min(e) - begin)
            })
    }

    pub fn insert(&mut self, start: u64, bytes: u64) {
        if bytes == 0 {
            return;
        }
        let end = start + bytes;
        let ranges = &mut self.ranges;
        if ranges.last().is_none_or(|&(_, e)| e < start) {
            ranges.push((start, end));
            return;
        }
        let first = ranges.partition_point(|&(_, e)| e < start);
        if ranges[first].0 > end {
            ranges.insert(first, (start, end));
            return;
        }
        if ranges[first].1 >= end {
            ranges[first].0 = ranges[first].0.min(start);
            return;
        }
        // Extending to the last overlap cannot reach its nonadjacent successor.
        let last = first + 1 + ranges[first + 1..].partition_point(|&(s, _)| s <= end);
        ranges[first] = (ranges[first].0.min(start), ranges[last - 1].1.max(end));
        ranges.drain(first + 1..last);
    }

    pub fn subtract(&mut self, start: u64, bytes: u64) {
        if bytes == 0 {
            return;
        }
        let end = start + bytes;
        let ranges = &mut self.ranges;
        let mut first = ranges.partition_point(|&(_, e)| e <= start);
        if first == ranges.len() || ranges[first].0 >= end {
            return;
        }
        if ranges[first].0 < start {
            let stop = ranges[first].1;
            ranges[first].1 = start;
            first += 1;
            if stop > end {
                ranges.insert(first, (end, stop));
                return;
            }
        }
        let last = first + ranges[first..].partition_point(|&(_, e)| e <= end);
        if let Some((s, _)) = ranges.get_mut(last) {
            *s = (*s).max(end);
        }
        ranges.drain(first..last);
    }

    /// Subtract a sorted batch without shifting the remaining tail for
    /// every removed interval. A cut can span several disjoint ranges.
    pub fn subtract_set(&mut self, other: &Self) {
        let mut cuts = other.ranges.as_slice();
        if cuts.len() <= 4 {
            // Avoid rebuilding a large span for a few distant edits.
            for &(start, end) in cuts.iter().rev() {
                self.subtract(start, end - start);
            }
            return;
        }
        let first = self.ranges.partition_point(|&(_, end)| end <= cuts[0].0);
        let limit = cuts.last().unwrap().1;
        let last = self.ranges.partition_point(|&(start, _)| start < limit);
        if first == last {
            return;
        }
        let mut kept = Vec::new();
        for &(mut start, end) in &self.ranges[first..last] {
            while let Some(&(lo, hi)) = cuts.first() {
                if lo >= end {
                    break;
                }
                if start < lo {
                    kept.push((start, lo));
                }
                start = start.max(hi);
                if hi >= end {
                    // This cut may also reach the following range.
                    break;
                }
                cuts = &cuts[1..];
            }
            if start < end {
                kept.push((start, end));
            }
        }
        self.ranges.splice(first..last, kept);
    }

    pub fn append(&mut self, other: &mut Self) {
        if self.is_empty() {
            std::mem::swap(self, other);
        } else {
            self.extend(other.iter());
            other.clear();
        }
    }
}

impl Extend<(u64, u64)> for RangeSet {
    fn extend<T: IntoIterator<Item = (u64, u64)>>(&mut self, ranges: T) {
        for (start, bytes) in ranges {
            self.insert(start, bytes);
        }
    }
}

impl FromIterator<(u64, u64)> for RangeSet {
    fn from_iter<T: IntoIterator<Item = (u64, u64)>>(ranges: T) -> Self {
        let mut result = Self::default();
        result.extend(ranges);
        result
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn coverage<const N: usize>(set: &RangeSet) -> [bool; N] {
        let mut result = [false; N];
        let mut previous_end = None;
        for (start, bytes) in set.iter() {
            assert!(bytes != 0);
            if let Some(previous_end) = previous_end {
                assert!(previous_end < start, "overlapping or adjacent intervals");
            }
            result[start as usize..(start + bytes) as usize].fill(true);
            previous_end = Some(start + bytes);
        }
        result
    }

    #[test]
    fn subtraction_matches_exact_byte_coverage() {
        for seed in 0..4 {
            let initial: [bool; 64] = std::array::from_fn(|i| (i * 7 + seed * 13) % 19 < 11);
            let ranges: RangeSet = initial
                .iter()
                .enumerate()
                .filter(|(_, present)| **present)
                .map(|(i, _)| (i as u64, 1))
                .collect();
            for start in 0..=64 {
                for end in start..=64 {
                    let mut set = ranges.clone();
                    set.subtract(start as u64, (end - start) as u64);
                    let mut expected = initial;
                    expected[start..end].fill(false);
                    assert_eq!(
                        coverage(&set),
                        expected,
                        "seed={seed}, window={start}..{end}"
                    );
                }
            }
            for written in [&[][..], &[(2, 3)][..], &[(63, 1), (2, 3), (13, 7)][..]] {
                let mut set = ranges.clone();
                let mut expected = initial;
                for &(start, bytes) in written {
                    set.subtract(start, bytes);
                    expected[start as usize..(start + bytes) as usize].fill(false);
                }
                assert_eq!(coverage(&set), expected);
            }
        }
    }

    #[test]
    fn batch_subtraction_matches_individual_cuts() {
        let mut state = 0x4abc_1234u32;
        let mut next = || {
            state ^= state << 13;
            state ^= state >> 17;
            state ^= state << 5;
            u64::from(state)
        };
        for i in 0..512 {
            let mut original = RangeSet::default();
            let mut cuts = RangeSet::default();
            for _ in 0..i % 40 {
                original.insert(next() % 1024, 1 + next() % 64);
            }
            for _ in 0..i % 31 {
                cuts.insert(next() % 1024, 1 + next() % 48);
            }
            let mut expected = original.clone();
            for (start, size) in cuts.iter() {
                expected.subtract(start, size);
            }
            original.subtract_set(&cuts);
            assert_eq!(original, expected, "case {i}");
        }
    }

    #[test]
    fn mixed_updates_and_queries_match_bytes_and_preserve_normalization() {
        let mut set = RangeSet::default();
        let mut expected = [false; 64];
        let mut state = 0x12345678u32;
        for index in 0..2048 {
            state ^= state << 13;
            state ^= state >> 17;
            state ^= state << 5;
            let start = (state as usize) % 65;
            let end = start + ((state >> 8) as usize) % (65 - start);
            if index % 3 == 0 {
                set.insert(start as u64, (end - start) as u64);
                expected[start..end].fill(true);
            } else {
                set.subtract(start as u64, (end - start) as u64);
                expected[start..end].fill(false);
            }
            assert_eq!(coverage(&set), expected);
            for (begin, end) in [(0, 64), (start, end), (11, 43), (64, 64)] {
                assert_eq!(
                    set.contains(begin as u64, (end - begin) as u64),
                    expected[begin..end].iter().all(|&v| v)
                );
                assert_eq!(
                    set.intersects(begin as u64, (end - begin) as u64),
                    expected[begin..end].iter().any(|&v| v)
                );
                let clipped: RangeSet = set
                    .intersections(begin as u64, (end - begin) as u64)
                    .collect();
                let mut clipped_expected = [false; 64];
                clipped_expected[begin..end].copy_from_slice(&expected[begin..end]);
                assert_eq!(coverage(&clipped), clipped_expected);
            }
        }
    }

    #[test]
    fn packed_depth_aliases_retain_stencil_holes_across_fragmented_updates() {
        const TEXELS: u64 = 16384;
        let mut set = RangeSet::from_range(0, TEXELS * 4);
        for texel in 0..TEXELS {
            set.subtract(texel * 4, 3);
        }
        assert_eq!(set.iter().count() as u64, TEXELS);
        for texel in 0..TEXELS {
            assert!(!set.intersects(texel * 4, 3));
            assert!(set.contains(texel * 4 + 3, 1));
        }
        for texel in (0..TEXELS).rev() {
            set.subtract(texel * 4 + 3, 1);
        }
        assert!(set.is_empty());
    }

    #[test]
    fn draining_changes_unites_coverage_and_consumes_the_source() {
        let mut current: RangeSet = [(4, 3), (16, 8)].into_iter().collect();
        let mut changes: RangeSet = [(0, 5), (7, 9), (31, 1)].into_iter().collect();
        current.append(&mut changes);
        assert!(changes.is_empty());
        assert_eq!(current.iter().collect::<Vec<_>>(), [(0, 24), (31, 1)]);
        changes.append(&mut current);
        assert!(current.is_empty());
        assert_eq!(changes.iter().collect::<Vec<_>>(), [(0, 24), (31, 1)]);
        let mut high = RangeSet::from_range(u64::MAX - 10, 10);
        high.subtract(u64::MAX - 8, 5);
        assert_eq!(
            high.iter().collect::<Vec<_>>(),
            [(u64::MAX - 10, 2), (u64::MAX - 3, 3)]
        );
    }
}
