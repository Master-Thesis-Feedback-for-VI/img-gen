use std::collections::BTreeMap;

use imageproc::rect::Rect;

#[derive(Clone, Default)]
struct Selection {
    indices: Vec<usize>,
    preferred_count: usize,
}

pub(super) fn maximum_non_overlapping_labels(
    rectangles: &[Rect],
    is_deprioritized: impl Fn(usize) -> bool,
) -> Vec<usize> {
    let mut remaining: Vec<_> = (0..rectangles.len()).collect();
    let mut chosen = Vec::new();

    // Rectangles with no chain of overlaps between them can be solved independently.
    while let Some(first) = remaining.pop() {
        let mut component = vec![first];
        let mut visited = 0;
        while let Some(&candidate) = component.get(visited) {
            remaining.retain(|&other| {
                let overlaps = rectangles[candidate].intersect(rectangles[other]).is_some();
                if overlaps {
                    component.push(other);
                }
                !overlaps
            });
            visited += 1;
        }

        chosen.extend(select_component_labels(
            rectangles,
            component,
            &is_deprioritized,
        ));
    }

    chosen
}

fn select_component_labels(
    rectangles: &[Rect],
    component: Vec<usize>,
    is_deprioritized: &impl Fn(usize) -> bool,
) -> Vec<usize> {
    let mut horizontal = component.clone();
    horizontal.sort_unstable_by_key(|&index| (rectangles[index].left(), rectangles[index].top()));
    let mut vertical = component.clone();
    vertical.sort_unstable_by_key(|&index| (rectangles[index].top(), rectangles[index].left()));

    // Fewer active labels usually means fewer distinct sets of blocked labels.
    let order = [vertical, horizontal, component]
        .into_iter()
        .min_by_key(|order| peak_active_labels(rectangles, order))
        .unwrap();

    const BITS_PER_WORD: usize = u64::BITS as usize;
    let words = order.len().div_ceil(BITS_PER_WORD);
    let mut states = BTreeMap::from([(vec![0u64; words], Selection::default())]);

    for (index, &candidate) in order.iter().enumerate() {
        let mut conflicts = vec![0u64; words];
        for (later, &other) in order.iter().enumerate().skip(index + 1) {
            if rectangles[candidate].intersect(rectangles[other]).is_some() {
                conflicts[later / BITS_PER_WORD] |= 1 << (later % BITS_PER_WORD);
            }
        }

        // Maximize label count first, then maximize the number of preferred labels.
        let mut next = BTreeMap::new();
        let mut record = |blocked, selected: Selection| {
            let best: &mut Selection = next.entry(blocked).or_default();
            if (selected.indices.len(), selected.preferred_count)
                > (best.indices.len(), best.preferred_count)
            {
                *best = selected;
            }
        };
        let preferred = usize::from(!is_deprioritized(candidate));
        let word = index / BITS_PER_WORD;
        let bit = 1 << (index % BITS_PER_WORD);
        for (mut blocked, selected) in states {
            if blocked[word] & bit == 0 {
                let blocked_with_candidate =
                    blocked.iter().zip(&conflicts).map(|(a, b)| a | b).collect();
                let mut with_candidate = selected.clone();
                with_candidate.indices.push(candidate);
                with_candidate.preferred_count += preferred;
                record(blocked_with_candidate, with_candidate);
            }
            blocked[word] &= !bit;
            record(blocked, selected);
        }
        states = next;
    }

    // All choices now share the empty blocked set.
    states.into_values().next().unwrap_or_default().indices
}

fn peak_active_labels(rectangles: &[Rect], order: &[usize]) -> usize {
    // A label is active until its last potential conflict has been processed.
    let mut active_counts = vec![0; order.len()];
    for (index, &candidate) in order.iter().enumerate() {
        let rectangle = rectangles[candidate];
        if let Some(last) = (index + 1..order.len())
            .rfind(|&later| rectangle.intersect(rectangles[order[later]]).is_some())
        {
            for count in &mut active_counts[index..last] {
                *count += 1;
            }
        }
    }
    active_counts.into_iter().max().unwrap_or_default()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn chooses_two_adjacent_labels_over_one_that_overlaps_both() {
        let rectangles = [
            Rect::at(9, 0).of_size(10, 10),
            Rect::at(0, 0).of_size(10, 10),
            Rect::at(10, 0).of_size(10, 10),
        ];

        let mut selected = maximum_non_overlapping_labels(&rectangles, |index| index != 0);
        selected.sort_unstable();
        assert_eq!(selected, vec![1, 2]);
    }

    #[test]
    fn prefers_a_non_handbag_label_when_the_count_is_equal() {
        let rectangles = [
            Rect::at(0, 0).of_size(10, 10),
            Rect::at(1, 0).of_size(10, 10),
        ];

        let selected = maximum_non_overlapping_labels(&rectangles, |index| index == 1);
        assert_eq!(selected, vec![0]);
    }
}
