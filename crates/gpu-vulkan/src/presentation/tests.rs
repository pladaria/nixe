use super::*;

#[test]
fn menu_and_hotkeys_share_settings_and_resolution_limits() {
    let [native, one_and_half, double, triple] = RESOLUTION_SCALES;
    let initial = VideoSettings {
        resolution_scale: one_and_half,
        scaling_filter: nixe_video::ScalingFilter::Nearest,
        anti_aliasing: nixe_video::AntiAliasing::Smaa,
    };
    let client = PresentationClient::new(initial, true);
    assert_eq!(client.video_settings(), initial);
    assert_eq!(client.resolution_scales(), &[native, one_and_half, double]);
    client.set_video_setting(VideoSetting::ResolutionScale(triple));
    assert_eq!(client.take_video_settings(), None);
    client.cycle_resolution();
    assert_eq!(client.video_settings().resolution_scale, double);
    client.cycle_resolution();
    client.cycle_anti_aliasing();
    client.set_video_setting(VideoSetting::ScalingFilter(
        nixe_video::ScalingFilter::Lanczos,
    ));
    let selected = client.video_settings();
    assert_eq!(selected.resolution_scale, native);
    assert_eq!(selected.anti_aliasing, nixe_video::AntiAliasing::None);
    assert_eq!(selected.scaling_filter, nixe_video::ScalingFilter::Lanczos);
    assert_eq!(client.take_video_settings(), Some(selected));
    assert_eq!(client.take_video_settings(), None);
    client.cycle_scaling_filter();
    assert_eq!(
        client.take_video_settings().unwrap().scaling_filter,
        nixe_video::ScalingFilter::Gaussian
    );
    client.set_video_setting(VideoSetting::ScalingFilter(nixe_video::ScalingFilter::Fsr));
    client.cycle_scaling_filter();
    assert_eq!(
        client.video_settings().scaling_filter,
        initial.scaling_filter
    );

    let switch1 = PresentationClient::new(initial, false);
    switch1.set_video_setting(VideoSetting::ResolutionScale(double));
    switch1.cycle_resolution();
    assert_eq!(
        switch1.take_video_settings().unwrap().resolution_scale,
        triple
    );
}

#[test]
fn game_frame_count_accumulates_only_fresh_presents_in_active_intervals() {
    let client = PresentationClient::default();
    client.record_presented(true);
    assert_eq!(client.counted_game_frames(), 0);

    client.set_game_frame_counting(true);
    for _ in 0..70 {
        client.record_presented(true);
    }
    client.record_presented(false);
    assert_eq!(client.take_presented().len(), 64);
    client.set_game_frame_counting(false);
    client.record_presented(true);
    assert_eq!(client.counted_game_frames(), 70);

    client.set_game_frame_counting(true);
    client.record_presented(true);
    client.set_game_frame_counting(false);
    assert_eq!(client.counted_game_frames(), 71);
}

#[test]
fn canceled_or_rejected_host_packets_dispose_unapplied_ui_deltas() {
    fn packet() -> HostFrame {
        let mut textures = egui::TexturesDelta::default();
        textures
            .set
            .entry(egui::TextureId::Managed(0))
            .or_default()
            .push(egui::epaint::ImageDelta::full(
                egui::ColorImage::filled([1, 1], egui::Color32::WHITE),
                egui::TextureOptions::LINEAR,
            ));
        HostFrame {
            frame: None,
            size: [8, 8],
            top_inset: 0,
            ui: Some(UiFrame {
                primitives: vec![],
                textures,
                pixels_per_point: 1.,
                menu_bar_only: false,
            }),
            screenshot: None,
        }
    }
    let client = PresentationClient::default();
    client.submit(packet()).unwrap();
    assert!(!client.ready().unwrap());
    assert!(client.submit(packet()).is_err());
    client.close();
    assert!(client.stopped());
    assert!(client.submit(packet()).is_err());
    let failed = PresentationClient::default();
    failed.fail("presentation failed".into());
    assert!(failed.ready().is_err());
    assert_eq!(failed.submit(packet()).unwrap_err(), "presentation failed");
}
