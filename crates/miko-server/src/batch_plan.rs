/// Формирует диапазоны страниц для пачек так, чтобы не оставался крошечный «хвост»
/// на 1–5 страниц (например, 136 стр. при пачке 15 → 8×15 + 16, а не 9×15 + 1).
pub(crate) fn build_page_batch_ranges(total_len: usize, batch_sz: usize) -> Vec<(usize, usize)> {
    let sz = batch_sz.clamp(1, miko_core::AppConfig::MAX_BATCH_PAGES as usize);
    if total_len == 0 {
        return Vec::new();
    }
    if total_len <= sz {
        return vec![(0, total_len)];
    }
    let mut ranges: Vec<(usize, usize)> = Vec::new();
    let mut start = 0usize;
    while start < total_len {
        let end = (start + sz).min(total_len);
        ranges.push((start, end));
        start = end;
    }
    if ranges.len() >= 2 {
        let last_len = ranges[ranges.len() - 1].1 - ranges[ranges.len() - 1].0;
        let merge_threshold = (sz / 3).clamp(2, 6);
        let balance_threshold = (sz * 2) / 3;
        if last_len <= merge_threshold
            && sz + last_len <= miko_core::AppConfig::MAX_BATCH_PAGES as usize
        {
            let total_end = ranges.pop().unwrap().1;
            if let Some(prev) = ranges.last_mut() {
                prev.1 = total_end;
            }
        } else if last_len < balance_threshold {
            let last_end = ranges.pop().unwrap().1;
            let prev_start = ranges.pop().unwrap().0;
            let combined = last_end - prev_start;
            let mid = prev_start + combined.div_ceil(2);
            ranges.push((prev_start, mid));
            ranges.push((mid, last_end));
        }
    }
    ranges
}
