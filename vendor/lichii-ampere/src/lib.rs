//! Translate native vertex instruction words into a Maxwell instruction stream.

unsafe extern "C" {
    fn nixe_lower_vertex(
        words: *const u32,
        count: usize,
        output: *mut u64,
        capacity: usize,
        texture_bank: *mut u32,
    ) -> usize;
}

pub fn lower_vertex(source: &[[u32; 4]]) -> Option<(Vec<u64>, u32)> {
    if source.is_empty() || source.len() > 65_536 {
        return None;
    }
    let mut words = vec![0; source.len() * 4];
    let mut bank = 0;
    loop {
        // The C++ routine copies count four-word inputs and writes the result
        // only if all output words fit. It retains neither pointer.
        let count = unsafe {
            nixe_lower_vertex(
                source.as_ptr().cast(),
                source.len(),
                words.as_mut_ptr(),
                words.len(),
                &mut bank,
            )
        };
        if count == 0 {
            return None;
        }
        if count <= words.len() {
            words.truncate(count);
            return Some((words, bank));
        }
        words.resize(count, 0);
    }
}
