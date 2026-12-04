//! Cache-owned channel state. The active bank is accessed without a map
//! lookup; inactive banks retain their allocations and selections.
//! https://github.com/eden-emulator/mirror/blob/de7e6e01d43e8cf2ec193d74fa053b0d7949955f/src/video_core/control/channel_state_cache.h
use super::HashMap;

#[derive(Default)]
pub(crate) struct ChannelBanks<T: Default> {
    pub(crate) channel: Box<T>,
    channels: HashMap<u64, Option<Box<T>>>,
    current_channel: Option<u64>,
}
impl<T: Default> ChannelBanks<T> {
    pub(super) fn current_channel(&self) -> Option<u64> {
        self.current_channel
    }

    pub(crate) fn insert_channel(&mut self, id: u64, channel: T) {
        assert!(
            self.channels.insert(id, Some(Box::new(channel))).is_none(),
            "GPU channel already exists"
        );
    }
    pub(crate) fn bind_channel(&mut self, id: u64) {
        if self.current_channel == Some(id) {
            return;
        }
        let next = self
            .channels
            .get_mut(&id)
            .expect("registered GPU channel")
            .take()
            .expect("inactive GPU channel");
        let old = std::mem::replace(&mut self.channel, next);
        if let Some(previous) = self.current_channel.replace(id) {
            *self.channels.get_mut(&previous).unwrap() = Some(old);
        }
    }
    pub(crate) fn close_channel(&mut self, id: u64) {
        self.channels.remove(&id);
        if self.current_channel == Some(id) {
            self.current_channel = None;
            *self.channel = T::default();
        }
    }
    pub(super) fn banks_mut(&mut self) -> impl Iterator<Item = &mut T> {
        std::iter::once(self.channel.as_mut())
            .chain(self.channels.values_mut().flatten().map(Box::as_mut))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn switching_and_invalidation_preserve_each_channel_bank() {
        let mut banks = ChannelBanks::<u32>::default();
        banks.insert_channel(1, 10);
        banks.insert_channel(2, 20);
        banks.bind_channel(1);
        *banks.channel += 1;
        banks.bind_channel(1);
        assert_eq!(*banks.channel, 11);
        banks.bind_channel(2);
        assert_eq!(*banks.channel, 20);
        for bank in banks.banks_mut() {
            *bank += 1;
        }
        banks.bind_channel(1);
        assert_eq!(*banks.channel, 12);
        banks.close_channel(1);
        assert_eq!(*banks.channel, 0);
        assert_eq!(banks.current_channel(), None);
        banks.bind_channel(2);
        assert_eq!(*banks.channel, 21);
        banks.close_channel(2);
        assert_eq!(banks.banks_mut().count(), 1);
    }
}
