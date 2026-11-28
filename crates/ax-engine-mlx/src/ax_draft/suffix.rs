//! Contiguous suffix proposals from committed request tokens and frozen training counts.

use std::collections::{HashMap, VecDeque};
use std::path::Path;

use serde::Deserialize;

pub(crate) const MAX_SUFFIX_DEPTH: usize = 4;
const MIN_CONTEXT: usize = 4;
const MAX_CONTEXT: usize = 12;
const HISTORY_LIMIT: usize = 4096;
const MAX_TABLE_BYTES: u64 = 64 * 1024 * 1024;

#[derive(Deserialize)]
struct Artifact {
    version: u32,
    vocab_size: usize,
    #[serde(default)]
    policy: Policy,
    rows: Vec<(Vec<u32>, Vec<(Vec<u32>, u32)>)>,
}

#[derive(Clone, Copy, Default, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
enum Policy {
    #[default]
    Agreed,
    Consensus,
}

pub(crate) struct SuffixTable {
    rows: HashMap<Vec<u32>, Vec<(Vec<u32>, u32)>>,
    policy: Policy,
}

impl SuffixTable {
    pub(crate) fn load(path: &Path, vocab_size: usize) -> Result<Self, String> {
        let file = std::fs::File::open(path).map_err(|err| err.to_string())?;
        if file.metadata().map_err(|err| err.to_string())?.len() > MAX_TABLE_BYTES {
            return Err("AX Draft suffix table exceeds its size limit".into());
        }
        let artifact: Artifact = serde_json::from_reader(std::io::BufReader::new(file))
            .map_err(|err| err.to_string())?;
        if artifact.version != 1 || artifact.vocab_size != vocab_size {
            return Err("AX Draft suffix table targets an incompatible vocabulary".into());
        }
        let mut rows = HashMap::with_capacity(artifact.rows.len());
        let valid = |tokens: &[u32]| tokens.iter().all(|&token| (token as usize) < vocab_size);
        for (context, choices) in artifact.rows {
            if !(MIN_CONTEXT..=MAX_CONTEXT).contains(&context.len())
                || !valid(&context)
                || choices.is_empty()
                || choices.iter().any(|(tokens, votes)| {
                    !(2..=MAX_SUFFIX_DEPTH).contains(&tokens.len()) || !valid(tokens) || *votes == 0
                })
                || rows.insert(context, choices).is_some()
            {
                return Err(
                    "AX Draft suffix table contains an invalid or duplicate context".into(),
                );
            }
        }
        Ok(Self {
            rows,
            policy: artifact.policy,
        })
    }

    pub(crate) fn propose(
        &self,
        history: &[u32],
        first_token: Option<u32>,
        max_depth: usize,
    ) -> Option<Vec<u32>> {
        if first_token.is_none() && self.policy == Policy::Agreed {
            return None;
        }
        let max_context = history.len().min(MAX_CONTEXT);
        for depth in (2..=max_depth.min(MAX_SUFFIX_DEPTH)).rev() {
            for n in (MIN_CONTEXT..=max_context).rev() {
                let context = &history[history.len() - n..];
                let mut votes = HashMap::<&[u32], u64>::new();
                if let Some(entries) = self.rows.get(context) {
                    for (draft, count) in entries {
                        if let Some(prefix) = draft.get(..depth) {
                            *votes.entry(prefix).or_default() += u64::from(*count);
                        }
                    }
                }
                for window in history.windows(n + depth) {
                    if &window[..n] == context {
                        *votes.entry(&window[n..]).or_default() += 1;
                    }
                }
                let total: u64 = votes.values().sum();
                let Some((&proposal, &count)) = votes.iter().max_by_key(|(_, count)| *count) else {
                    continue;
                };
                let agreed = Some(proposal[0]) == first_token;
                let valid = match self.policy {
                    Policy::Agreed => agreed && 4 * count >= 3 * total,
                    Policy::Consensus if agreed => {
                        2 * count > total
                            || (2 * count == total
                                && votes.values().filter(|&&value| value == count).count() == 1)
                    }
                    Policy::Consensus => n >= 5 && count >= 2 && count == total,
                };
                if valid {
                    return Some(proposal.to_vec());
                }
            }
        }
        None
    }
}

#[derive(Default)]
pub(crate) struct SuffixHistory(VecDeque<u32>);

impl SuffixHistory {
    pub(crate) fn feed(&mut self, tokens: &[u32]) {
        let tokens = &tokens[tokens.len().saturating_sub(HISTORY_LIMIT)..];
        let drop = (self.0.len() + tokens.len()).saturating_sub(HISTORY_LIMIT);
        self.0.drain(..drop);
        self.0.extend(tokens);
    }

    /// Match only committed tokens, including the current verifier anchor.
    pub(crate) fn copied_continuation(&mut self, remaining: usize, eos: &[u32]) -> Option<&[u32]> {
        const MIN_MATCH: usize = 6;
        const MIN_COPY: usize = 4;
        const MAX_COPY: usize = 7;
        let width = remaining.saturating_sub(1).min(MAX_COPY);
        if width < MIN_COPY {
            return None;
        }
        let history = self.tokens();
        for n in (MIN_MATCH..=history.len().saturating_sub(MIN_COPY).min(16)).rev() {
            let suffix = &history[history.len() - n..];
            if let Some(start) = history[..history.len() - MIN_COPY]
                .windows(n)
                .rposition(|w| w == suffix)
            {
                let next = start + n;
                let candidate = &history[next..history.len().min(next + width)];
                let end = candidate
                    .iter()
                    .position(|t| eos.contains(t))
                    .unwrap_or(candidate.len());
                return (end >= MIN_COPY).then_some(&candidate[..end]);
            }
        }
        None
    }

    pub(crate) fn tokens(&mut self) -> &[u32] {
        self.0.make_contiguous()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn resident_copy_is_bounded_by_committed_history_budget_and_eos() {
        let mut history = SuffixHistory::default();
        history.feed(&[1, 2, 3, 4, 5, 6, 10, 11, 12, 13, 14, 15, 16, 17]);
        history.feed(&[1, 2, 3, 4, 5, 6]);
        assert_eq!(
            history.copied_continuation(10, &[]),
            Some(&[10, 11, 12, 13, 14, 15, 16][..])
        );
        assert_eq!(
            history.copied_continuation(5, &[]),
            Some(&[10, 11, 12, 13][..])
        );
        assert_eq!(
            history.copied_continuation(10, &[14]),
            Some(&[10, 11, 12, 13][..])
        );
        assert!(history.copied_continuation(4, &[]).is_none());
        assert!(history.copied_continuation(10, &[12]).is_none());
        history.feed(&[99]);
        assert!(history.copied_continuation(20, &[]).is_none());
    }

    #[test]
    fn copies_only_complete_continuations_and_agrees_with_first_proposal() {
        let table = SuffixTable {
            rows: HashMap::new(),
            policy: Policy::Agreed,
        };
        let tokens = [1, 2, 3, 4, 5, 9, 11, 1, 2, 3, 4, 5];
        assert_eq!(table.propose(&tokens, Some(9), 4), Some(vec![9, 11, 1, 2]));
        assert_eq!(table.propose(&tokens, Some(9), 2), Some(vec![9, 11]));
        assert_eq!(table.propose(&tokens, Some(8), 4), None);
        assert_eq!(table.propose(&tokens[7..], Some(9), 4), None);
    }

    #[test]
    fn local_and_frozen_votes_must_agree_enough() {
        let table = SuffixTable {
            rows: HashMap::from([(vec![1, 2, 3, 4], vec![(vec![5, 6], 2), (vec![5, 7], 1)])]),
            policy: Policy::Agreed,
        };
        assert_eq!(table.propose(&[1, 2, 3, 4], Some(5), 2), None);
        let tokens = [1, 2, 3, 4, 5, 6, 1, 2, 3, 4];
        assert_eq!(table.propose(&tokens, Some(5), 2), Some(vec![5, 6]));
    }

    #[test]
    fn artifact_checks_vocabulary_and_context() {
        let dir = std::env::temp_dir().join(format!("ax-suffix-test-{}", std::process::id()));
        std::fs::create_dir(&dir).expect("create suffix test directory");
        let path = dir.join("suffix.json");
        let valid = br#"{"version":1,"vocab_size":16,"rows":[[[1,2,3,4],[[[5,6],1]]]]}"#;
        std::fs::write(&path, valid).expect("write suffix index");
        assert!(SuffixTable::load(&path, 17).is_err());
        let table = SuffixTable::load(&path, 16).expect("read suffix index");
        assert_eq!(table.propose(&[1, 2, 3, 4], Some(5), 2), Some(vec![5, 6]));
        let consensus = br#"{"version":1,"vocab_size":16,"policy":"consensus","rows":[[[1,2,3,4,5],[[[6,7],2]]]]}"#;
        std::fs::write(&path, consensus).expect("write consensus suffix index");
        let table = SuffixTable::load(&path, 16).expect("read consensus suffix index");
        assert_eq!(table.propose(&[1, 2, 3, 4, 5], None, 2), Some(vec![6, 7]));
        assert_eq!(table.propose(&[1, 2, 3, 4, 5], None, 1), None);
        let unknown = br#"{"version":1,"vocab_size":16,"policy":"unknown","rows":[]}"#;
        std::fs::write(&path, unknown).expect("write unknown suffix policy");
        assert!(SuffixTable::load(&path, 16).is_err());
        let invalid = br#"{"version":1,"vocab_size":16,"rows":[[[1,2,3],[[[5,16],1]]]]}"#;
        std::fs::write(&path, invalid).expect("write invalid suffix index");
        assert!(SuffixTable::load(&path, 16).is_err());
        std::fs::remove_dir_all(&dir).expect("clean suffix test directory");
    }

    #[test]
    fn history_cap_is_enforced_for_prompt_and_commits() {
        let mut history = SuffixHistory::default();
        history.feed(&vec![1; HISTORY_LIMIT + 5]);
        history.feed(&[2, 3]);
        assert_eq!(history.tokens().len(), HISTORY_LIMIT);
        assert_eq!(&history.tokens()[HISTORY_LIMIT - 3..], &[1, 2, 3]);
    }

    #[test]
    fn consensus_requires_unique_support_and_long_unanimous_disagreement() {
        let context = vec![1, 2, 3, 4, 5];
        let mut table = SuffixTable {
            rows: HashMap::new(),
            policy: Policy::Consensus,
        };
        table
            .rows
            .insert(context.clone(), vec![(vec![6, 7], 2), (vec![6, 8], 2)]);
        assert_eq!(table.propose(&context, Some(6), 2), None);
        table.rows.insert(
            context.clone(),
            vec![(vec![6, 7], 2), (vec![6, 8], 1), (vec![6, 9], 1)],
        );
        assert_eq!(table.propose(&context, Some(6), 2), Some(vec![6, 7]));
        assert_eq!(table.propose(&context, None, 2), None);
        table.rows.insert(context.clone(), vec![(vec![6, 7], 2)]);
        assert_eq!(table.propose(&context, None, 2), Some(vec![6, 7]));
        assert_eq!(table.propose(&context, Some(9), 2), Some(vec![6, 7]));
        table.policy = Policy::Agreed;
        assert_eq!(table.propose(&context, None, 2), None);
    }
}
