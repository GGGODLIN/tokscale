//! Reconcile read-only Magpie gateway usage with local sources and attribute
//! Codex and OMP response-scoped usage to the model reported by Magpie.

use std::collections::{HashMap, HashSet};
use std::fs::File;
use std::io::{BufRead, BufReader, Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};
use std::sync::{Mutex, OnceLock};
use std::time::UNIX_EPOCH;

use rayon::prelude::*;
use serde::Deserialize;

use super::opencodex::{read_bounded_line, BoundedLine};
use super::{CostSource, EstimateStatus, SharedStr, UnifiedMessage};
use crate::{pricing::PricingService, TokenBreakdown};

#[derive(Debug, Deserialize)]
struct UsageRow {
    t: String,
    #[serde(default)]
    agent: String,
    model: String,
    #[serde(default)]
    served: String,
    #[serde(default)]
    provider: String,
    #[serde(default)]
    session: String,
    #[serde(default)]
    native_session: String,
    #[serde(rename = "in")]
    input: i64,
    out: i64,
    #[serde(default)]
    cache_read: i64,
    #[serde(default)]
    cache_write: i64,
    #[serde(default)]
    cache_write_1h: i64,
    #[serde(default)]
    reasoning: i64,
    #[serde(default)]
    response_id: Option<String>,
    #[serde(default)]
    ms: Option<i64>,
}

#[derive(Clone)]
struct Observation {
    message: UnifiedMessage,
    response_id: Option<String>,
    local_client: String,
    matched: bool,
}

#[derive(Clone, Default)]
struct CachedMagpieFile {
    file_len: u64,
    modified_ns: u64,
    consumed_offset: u64,
    prefix: Vec<u8>,
    ends_with_newline: bool,
    observations: Vec<Observation>,
    by_response: HashMap<String, Vec<usize>>,
    raw_by_response: HashMap<String, Vec<String>>,
    invalid_rows: usize,
}

type CodexResponseCacheEntry = (u64, u64, HashMap<String, String>);

static MAGPIE_FILE_CACHE: OnceLock<Mutex<HashMap<PathBuf, CachedMagpieFile>>> = OnceLock::new();
static CODEX_RESPONSE_IDS_CACHE: OnceLock<Mutex<HashMap<PathBuf, CodexResponseCacheEntry>>> =
    OnceLock::new();

#[cfg(not(test))]
fn load_bincode_cache<T: serde::de::DeserializeOwned + Default>(filename: &str) -> T {
    let path = crate::paths::get_cache_dir().join(filename);
    let Ok(file) = File::open(path) else {
        return T::default();
    };
    bincode::deserialize_from(BufReader::new(file)).unwrap_or_default()
}

#[cfg(not(test))]
fn save_bincode_cache<T: serde::Serialize>(filename: &str, value: &T) {
    let dir = crate::paths::get_cache_dir();
    if std::fs::create_dir_all(&dir).is_err() {
        return;
    }
    let tmp = dir.join(format!(".{filename}.{}.tmp", std::process::id()));
    let dst = dir.join(filename);
    if let Ok(bytes) = bincode::serialize(value) {
        if std::fs::write(&tmp, bytes).is_ok() {
            let _ = std::fs::rename(&tmp, &dst);
        } else {
            let _ = std::fs::remove_file(&tmp);
        }
    }
}

#[cfg(test)]
fn load_bincode_cache<T: Default>(_filename: &str) -> T {
    T::default()
}

#[cfg(test)]
fn save_bincode_cache<T>(_filename: &str, _value: &T) {}

fn file_meta_sig(path: &Path) -> Option<(u64, u64)> {
    let meta = path.metadata().ok()?;
    let modified_ns = meta
        .modified()
        .ok()?
        .duration_since(UNIX_EPOCH)
        .ok()?
        .as_nanos() as u64;
    Some((meta.len(), modified_ns))
}

fn canonical_json_string(raw: &str) -> Option<String> {
    serde_json::from_str::<serde_json::Value>(raw)
        .ok()
        .map(|v| v.to_string())
}

fn parse_magpie_line(trimmed: &str, state: &mut CachedMagpieFile) {
    let Ok(row) = serde_json::from_str::<UsageRow>(trimmed) else {
        state.invalid_rows += 1;
        return;
    };
    let Ok(timestamp) = chrono::DateTime::parse_from_rfc3339(&row.t) else {
        state.invalid_rows += 1;
        return;
    };
    if [
        row.input,
        row.out,
        row.cache_read,
        row.cache_write,
        row.cache_write_1h,
        row.reasoning,
    ]
    .iter()
    .any(|n| *n < 0)
    {
        state.invalid_rows += 1;
        return;
    }
    let id = row
        .response_id
        .filter(|id| !id.trim().is_empty())
        .map(|id| canonical_response_id(&id).to_string());
    // 同 response id 並不足以排除 retry；只有整筆 metadata 相同才是副本。
    if let Some(ref resp_id) = id {
        let bucket = state.raw_by_response.entry(resp_id.clone()).or_default();
        if !bucket.is_empty() {
            let Some(canonical) = canonical_json_string(trimmed) else {
                state.invalid_rows += 1;
                return;
            };
            let is_dup = bucket.iter().any(|prev| {
                prev == trimmed
                    || canonical_json_string(prev).as_deref() == Some(canonical.as_str())
            });
            if is_dup {
                return;
            }
        }
        bucket.push(trimmed.to_string());
    }
    let reasoning = row.reasoning.min(row.out);
    let model = if row.served.trim().is_empty() {
        row.model
    } else {
        row.served
    };
    let session = if !row.native_session.is_empty() {
        row.native_session
    } else if !row.session.is_empty() {
        row.session
    } else {
        "unknown".to_string()
    };
    let provider = if row.provider.is_empty() {
        "unknown".to_string()
    } else {
        row.provider
    };
    let mut message = UnifiedMessage::new(
        "magpie",
        model,
        provider,
        session,
        timestamp.timestamp_millis(),
        TokenBreakdown {
            input: row.input,
            output: row.out - reasoning,
            cache_read: row.cache_read,
            cache_write: row.cache_write,
            cache_write_1h: row.cache_write_1h.min(row.cache_write),
            reasoning,
        },
        0.0,
    );
    message.duration_ms = row.ms;
    message.agent = (!row.agent.is_empty()).then(|| SharedStr::from(row.agent.as_str()));
    message.dedup_key = id.clone().map(|id| format!("magpie:response:{id}"));
    let local_client = match row.agent.as_str() {
        "claude-code" | "claudecode" => "claude".to_string(),
        _ => row.agent,
    };
    if let Some(id) = &id {
        state
            .by_response
            .entry(id.clone())
            .or_default()
            .push(state.observations.len());
    }
    state.observations.push(Observation {
        message,
        response_id: id,
        local_client,
        matched: false,
    });
}

fn read_cached_magpie_file(path: &Path) -> Result<CachedMagpieFile, ()> {
    let mut file = File::open(path).map_err(|_| ())?;
    let (file_len, modified_ns) = file_meta_sig(path).unwrap_or((0, 0));
    let mut prefix = vec![0_u8; file_len.min(4096) as usize];
    if !prefix.is_empty() && file.read_exact(&mut prefix).is_err() {
        return Err(());
    }
    let cache = MAGPIE_FILE_CACHE.get_or_init(|| Mutex::new(HashMap::new()));
    let cached = cache
        .lock()
        .unwrap_or_else(|p| p.into_inner())
        .get(path)
        .cloned();

    let mut state = match cached {
        Some(existing)
            if existing.file_len == file_len
                && existing.modified_ns == modified_ns
                && existing.prefix == prefix =>
        {
            return Ok(existing);
        }
        Some(existing)
            if existing.ends_with_newline
                && file_len > existing.consumed_offset
                && prefix.len() >= existing.prefix.len()
                && prefix[..existing.prefix.len()] == existing.prefix[..] =>
        {
            existing
        }
        _ => CachedMagpieFile {
            prefix: prefix.clone(),
            ends_with_newline: true,
            ..CachedMagpieFile::default()
        },
    };

    if file.seek(SeekFrom::Start(state.consumed_offset)).is_err() {
        return Err(());
    }
    let mut reader = BufReader::new(file);
    let mut line = String::with_capacity(512);
    loop {
        line.clear();
        let bytes = match reader.read_line(&mut line) {
            Ok(0) => break,
            Ok(n) => n,
            Err(_) => {
                state.invalid_rows += 1;
                state.ends_with_newline = false;
                break;
            }
        };
        state.consumed_offset += bytes as u64;
        if !line.ends_with('\n') {
            state.ends_with_newline = false;
        }
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        parse_magpie_line(trimmed, &mut state);
    }
    state.file_len = file_len;
    state.modified_ns = modified_ns;
    state.prefix = prefix;
    cache
        .lock()
        .unwrap_or_else(|p| p.into_inner())
        .insert(path.to_path_buf(), state.clone());
    Ok(state)
}

pub(crate) fn load_codex_response_ids(paths: &[PathBuf]) -> HashMap<String, String> {
    let cache = CODEX_RESPONSE_IDS_CACHE
        .get_or_init(|| Mutex::new(load_bincode_cache("codex-response-ids-v1.bin")));
    let snapshot: HashMap<PathBuf, CodexResponseCacheEntry> =
        cache.lock().unwrap_or_else(|p| p.into_inner()).clone();
    let results: Vec<(
        PathBuf,
        Option<CodexResponseCacheEntry>,
        HashMap<String, String>,
    )> = paths
        .par_iter()
        .map(|path| {
            let sig = file_meta_sig(path);
            if let (Some((len, mtime)), Some((cached_len, cached_mtime, cached_ids))) =
                (sig, snapshot.get(path))
            {
                if len == *cached_len && mtime == *cached_mtime {
                    return (path.clone(), None, cached_ids.clone());
                }
            }
            let parsed = super::codex::parse_codex_file_incremental(path, 0, Default::default());
            if parsed.parse_succeeded {
                let update = sig.map(|(len, mtime)| (len, mtime, parsed.response_ids.clone()));
                (path.clone(), update, parsed.response_ids)
            } else {
                (path.clone(), None, HashMap::new())
            }
        })
        .collect();

    let mut merged = HashMap::new();
    let mut any_updated = false;
    let mut guard = cache.lock().unwrap_or_else(|p| p.into_inner());
    for (path, update, ids) in results {
        if let Some(entry) = update {
            guard.insert(path, entry);
            any_updated = true;
        }
        merged.extend(ids);
    }
    if any_updated {
        save_bincode_cache("codex-response-ids-v1.bin", &*guard);
    }
    merged
}

#[derive(Default)]
pub(crate) struct Reconciliation {
    observations: Vec<Observation>,
    by_response: HashMap<String, Vec<usize>>,
    pub codex_response_ids: HashMap<String, String>,
    emitted: HashSet<String>,
    unknown_local_clients: HashSet<String>,
    ambiguous_responses: HashSet<String>,
    selected: HashSet<String>,
    all_clients: bool,
    invalid_rows: usize,
    excluded_rows: usize,
    excluded_tokens: i64,
}

fn canonical_response_id(id: &str) -> &str {
    // 此 alias 只代表 Responses 經 Messages 相容層後的同一回應。
    if id.starts_with("msg_resp_") {
        &id[4..]
    } else {
        id
    }
}

fn local_response_id<'a>(
    message: &'a UnifiedMessage,
    codex: &'a HashMap<String, String>,
) -> Option<&'a str> {
    let key = message.dedup_key.as_deref()?;
    if let Some(id) = codex.get(key) {
        return Some(id);
    }
    if message.client == "claude" && !key.contains(":advisor:") {
        return key
            .strip_prefix("message:")
            .or_else(|| key.split_once(':').map(|(id, _)| id));
    }
    if let Some((_, id)) = key.split_once(":response:") {
        if matches!(
            message.client.as_str(),
            "pi" | "omp" | "senpi" | "kimchi" | "prime-agent"
        ) {
            return Some(id);
        }
    }
    if message.client == "codex" && key.starts_with("codex:usage-record:") {
        return key
            .rsplit_once(':')
            .map(|(_, id)| id)
            .filter(|id| id.starts_with("resp_"));
    }
    None
}

impl Reconciliation {
    pub(crate) fn read(paths: &[PathBuf], clients: &[String]) -> Self {
        let mut result = Self {
            selected: clients.iter().cloned().collect(),
            all_clients: clients.is_empty(),
            ..Self::default()
        };
        if paths.len() == 1 {
            match read_cached_magpie_file(&paths[0]) {
                Ok(cached) => {
                    result.observations = cached.observations;
                    result.by_response = cached.by_response;
                    result.invalid_rows = cached.invalid_rows;
                }
                Err(()) => {
                    result.invalid_rows += 1;
                }
            }
            return result;
        }
        let mut combined = CachedMagpieFile::default();
        for path in paths {
            let Ok(file) = File::open(path) else {
                combined.invalid_rows += 1;
                continue;
            };
            for line in BufReader::new(file).lines() {
                let Ok(line) = line else {
                    combined.invalid_rows += 1;
                    break;
                };
                let trimmed = line.trim();
                if trimmed.is_empty() {
                    continue;
                }
                parse_magpie_line(trimmed, &mut combined);
            }
        }
        result.observations = combined.observations;
        result.by_response = combined.by_response;
        result.invalid_rows = combined.invalid_rows;
        result
    }

    pub(crate) fn is_empty(&self) -> bool {
        self.observations.is_empty()
    }

    pub(crate) fn reconcile(
        &mut self,
        message: &mut UnifiedMessage,
        pricing: Option<&PricingService>,
    ) -> bool {
        if message.client == "magpie" {
            return true;
        }
        let Some(id) =
            local_response_id(message, &self.codex_response_ids).map(canonical_response_id)
        else {
            self.unknown_local_clients
                .insert(message.client.to_string());
            return true;
        };
        let Some(indices) = self.by_response.get(id) else {
            return true;
        };
        if indices.len() != 1 {
            self.ambiguous_responses.insert(id.to_string());
            return true;
        }
        let observation = &mut self.observations[indices[0]];
        observation.matched = true;
        if !self.emitted.insert(id.to_string()) {
            return false;
        }
        message.tokens = observation.message.tokens.clone();
        message.model_id = observation.message.model_id.clone();
        if observation.message.provider_id != "unknown" {
            message.provider_id = observation.message.provider_id.clone();
        }
        message.pricing_model_id = None;
        message.model_attribution_conflicted = false;
        message.cost = 0.0;
        message.cost_source = CostSource::Unknown;
        message.estimate_status = EstimateStatus::Unpriced;
        crate::apply_pricing_if_available(message, pricing);
        true
    }

    pub(crate) fn has_match(&self, message: &UnifiedMessage) -> bool {
        local_response_id(message, &self.codex_response_ids)
            .is_some_and(|id| self.emitted.contains(canonical_response_id(id)))
    }

    pub(crate) fn remaining(&mut self, pricing: Option<&PricingService>) -> Vec<UnifiedMessage> {
        let mut messages = Vec::new();
        for observation in &self.observations {
            if observation.matched {
                continue;
            }
            let selected_agent = self.all_clients
                || self.selected.contains(&observation.local_client)
                || (observation.local_client.is_empty()
                    && self.selected.iter().any(|client| client != "magpie"));
            let uncertain = selected_agent
                && (observation.local_client.is_empty()
                    || self
                        .unknown_local_clients
                        .contains(&observation.local_client)
                    || !matches!(
                        observation.local_client.as_str(),
                        "claude" | "codex" | "pi" | "omp" | "senpi" | "kimchi" | "prime-agent"
                    ));
            let ambiguous = observation
                .response_id
                .as_ref()
                .is_some_and(|id| self.ambiguous_responses.contains(id));
            let local_sources_selected =
                self.all_clients || self.selected.iter().any(|client| client != "magpie");
            if local_sources_selected
                && (observation.response_id.is_none() || uncertain || ambiguous)
            {
                self.excluded_rows += 1;
                self.excluded_tokens = self
                    .excluded_tokens
                    .saturating_add(observation.message.tokens.total());
                continue;
            }
            if self.all_clients || self.selected.contains("magpie") {
                let mut message = observation.message.clone();
                crate::apply_pricing_if_available(&mut message, pricing);
                messages.push(message);
            }
        }
        messages
    }

    pub(crate) fn warnings(&self) -> Vec<String> {
        let mut warnings = Vec::new();
        if self.invalid_rows > 0 {
            warnings.push(format!("Warning: Magpie skipped {} unreadable or malformed usage records; usage is incomplete.", self.invalid_rows));
        }
        if self.excluded_rows > 0 {
            warnings.push(format!("Magpie: excluded {} rows / {} tokens (overlap unverified). Totals are conservative. Exact IDs: Claude Code, Codex token_usage_record, Pi-family responseId; other source identities unverified.", self.excluded_rows, self.excluded_tokens));
        }
        warnings
    }
}

#[derive(Deserialize)]
struct LedgerRow {
    agent: Option<String>,
    response_id: Option<String>,
    provider: Option<String>,
    served: Option<String>,
    req: Option<String>,
    #[serde(rename = "in")]
    input: Option<i64>,
    out: Option<i64>,
    cache_read: Option<i64>,
    cache_write: Option<i64>,
    reasoning: Option<i64>,
    status: Option<i32>,
    err: Option<String>,
    source: Option<String>,
    computer: Option<String>,
    via: Option<String>,
    rejected: Option<bool>,
    handed_on: Option<bool>,
    tier_served: Option<String>,
}

fn codex_response_id(message: &UnifiedMessage) -> Option<&str> {
    if message.client != "codex"
        || message.message_count != 1
        || message.model_attribution_conflicted
    {
        return None;
    }
    let key = message
        .dedup_key
        .as_deref()?
        .strip_prefix("codex:usage-record:")?;
    let (scope, id) = key.split_once(':')?;
    (!scope.is_empty() && !id.is_empty() && !id.contains(':')).then_some(id)
}

fn omp_response_id(message: &UnifiedMessage) -> Option<&str> {
    if message.client != "omp" || message.message_count != 1 || message.model_attribution_conflicted
    {
        return None;
    }
    let key = message
        .dedup_key
        .as_deref()?
        .strip_prefix("omp:response:")?;
    let trimmed = key.trim();
    (!trimmed.is_empty()).then_some(trimmed)
}

fn ledger_path(home: &str, use_env_roots: bool) -> PathBuf {
    if use_env_roots {
        if let Some(root) = std::env::var_os("XDG_CONFIG_HOME").map(PathBuf::from) {
            if root.is_absolute() {
                return root.join("magpie/usage.jsonl");
            }
        }
    }
    PathBuf::from(home).join(".config/magpie/usage.jsonl")
}

fn attribute_client_responses<F>(
    home: &str,
    use_env_roots: bool,
    messages: &mut [UnifiedMessage],
    already_attributed: &HashSet<usize>,
    agent: &str,
    extract_response_id: F,
) -> usize
where
    F: Fn(&UnifiedMessage) -> Option<&str>,
{
    let mut wanted = HashMap::new();
    for (index, message) in messages.iter().enumerate() {
        if already_attributed.contains(&index) {
            continue;
        }
        if let Some(id) = extract_response_id(message) {
            wanted
                .entry(id.to_string())
                .and_modify(|slot| *slot = None)
                .or_insert(Some(index));
        }
    }
    if wanted.is_empty() {
        return 0;
    }

    let Ok(file) = File::open(ledger_path(home, use_env_roots)) else {
        return 0;
    };
    let mut reader = BufReader::new(file);
    let mut line = Vec::new();
    let mut rows: HashMap<String, Option<LedgerRow>> = HashMap::new();
    loop {
        match read_bounded_line(&mut reader, &mut line) {
            Ok(BoundedLine::Eof) => break,
            Ok(BoundedLine::Oversized) => continue,
            Ok(BoundedLine::Line) => {}
            Err(_) => return 0,
        }
        let Ok(row) = simd_json::serde::from_slice::<LedgerRow>(&mut line) else {
            continue;
        };
        let Some(id) = row
            .response_id
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
        else {
            continue;
        };
        if !wanted.contains_key(id) {
            continue;
        }
        rows.entry(id.to_string())
            .and_modify(|existing| *existing = None)
            .or_insert(Some(row));
    }

    let mut attributed = 0;
    for (id, index) in wanted {
        let (Some(index), Some(Some(row))) = (index, rows.remove(&id)) else {
            continue;
        };
        let message = &mut messages[index];
        let (Some(provider), Some(served), Some(input), Some(output)) = (
            row.provider.as_deref(),
            row.served.as_deref(),
            row.input,
            row.out,
        ) else {
            continue;
        };
        let served = served.trim();
        let lower = served.to_ascii_lowercase();
        let gateway_input = input
            .checked_add(row.cache_read.unwrap_or(0))
            .and_then(|n| n.checked_add(row.cache_write.unwrap_or(0)));
        let recorded_input = message
            .tokens
            .input
            .checked_add(message.tokens.cache_read)
            .and_then(|n| n.checked_add(message.tokens.cache_write));
        let recorded_output = message.tokens.output.checked_add(message.tokens.reasoning);
        if row.agent.as_deref() != Some(agent)
            || !row
                .status
                .is_some_and(|status| (200..300).contains(&status))
            || row.err.as_deref().is_some_and(|err| !err.is_empty())
            || row.source.as_deref() == Some("reported")
            || row
                .computer
                .as_deref()
                .is_some_and(|computer| !computer.is_empty())
            || row.via.as_deref().is_some_and(|via| !via.is_empty())
            || row.rejected == Some(true)
            || row.handed_on == Some(true)
            || provider.trim().is_empty()
            || served.is_empty()
            || lower == "auto"
            || lower == "agent_review"
            || crate::pricing::lookup::is_routing_label(served)
            || lower.starts_with("group/")
            || lower.contains("/group/")
            || lower.ends_with("/auto")
            || row
                .req
                .as_deref()
                .is_some_and(|req| req.eq_ignore_ascii_case(served))
            || row.req.as_deref().is_some_and(|req| {
                !req.trim().is_empty() && !req.trim().eq_ignore_ascii_case(message.model_id.trim())
            })
            || input < 0
            || output < 0
            || row.cache_read.unwrap_or(0) < 0
            || row.cache_write.unwrap_or(0) < 0
            || row.reasoning.unwrap_or(0) < 0
            || row
                .cache_read
                .is_some_and(|tokens| tokens != message.tokens.cache_read)
            || row
                .cache_write
                .is_some_and(|tokens| tokens != message.tokens.cache_write)
            || (agent == "codex"
                && row
                    .reasoning
                    .is_some_and(|tokens| tokens != message.tokens.reasoning))
            || (agent == "omp"
                && (row.reasoning.is_some_and(|r| r > output)
                    || (message.tokens.reasoning > 0
                        && row
                            .reasoning
                            .is_some_and(|tokens| tokens != message.tokens.reasoning))))
            || gateway_input.is_none()
            || gateway_input != recorded_input
            || Some(output) != recorded_output
        {
            continue;
        }
        let changed_model = message.model_id != served;
        let changed_tier = row
            .tier_served
            .as_ref()
            .is_some_and(|tier| message.service_tier.as_deref() != Some(tier.as_str()));
        if !changed_model && message.provider_id == provider && !changed_tier {
            continue;
        }
        message.model_id = served.into();
        message.provider_id = provider.into();
        message.pricing_model_id = None;
        if changed_model || row.tier_served.is_some() {
            message.service_tier = row.tier_served.map(SharedStr::from);
        }
        if !message.has_authoritative_cost() {
            message.cost = 0.0;
            message.cost_source = CostSource::Unknown;
        }
        attributed += 1;
    }
    attributed
}

/// Use a unique, completed local gateway response only when its counters agree
/// with the Codex response record. The ledger never supplies additional usage.
pub(crate) fn attribute_codex_responses(
    home: &str,
    use_env_roots: bool,
    messages: &mut [UnifiedMessage],
    already_attributed: &HashSet<usize>,
) -> usize {
    attribute_client_responses(
        home,
        use_env_roots,
        messages,
        already_attributed,
        "codex",
        codex_response_id,
    )
}

/// Use a unique, completed local gateway response only when its counters agree
/// with the confirmed OMP response record. The ledger never supplies additional usage.
pub(crate) fn attribute_omp_responses(
    home: &str,
    use_env_roots: bool,
    messages: &mut [UnifiedMessage],
) -> usize {
    let already_attributed = HashSet::new();
    attribute_client_responses(
        home,
        use_env_roots,
        messages,
        &already_attributed,
        "omp",
        omp_response_id,
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;

    fn ledger(rows: &str, clients: &[&str]) -> (tempfile::NamedTempFile, Reconciliation) {
        let mut file = tempfile::NamedTempFile::new().unwrap();
        file.write_all(rows.as_bytes()).unwrap();
        let state = Reconciliation::read(
            &[file.path().to_path_buf()],
            &clients.iter().map(|s| s.to_string()).collect::<Vec<_>>(),
        );
        (file, state)
    }

    const ROW: &str = r#"{"t":"2026-10-18T02:50:24Z","agent":"claude","model":"alias","served":"physical-model","in":67878,"out":298,"cache_read":65187,"response_id":"msg_demo"}"#;

    #[test]
    fn exact_match_overrides_usage_and_preserves_local_metadata() {
        let (_file, mut state) = ledger(ROW, &[]);
        let mut message = UnifiedMessage::new_with_dedup(
            "claude",
            "alias",
            "google",
            "session-demo",
            1234,
            TokenBreakdown {
                input: 122042,
                ..Default::default()
            },
            2.0,
            Some("msg_demo:req_demo".into()),
        );
        message.session_title = Some("Local title".into());
        assert!(state.reconcile(&mut message, None));
        assert_eq!(message.tokens.total(), 133363);
        assert_eq!(message.session_id, "session-demo");
        assert_eq!(message.timestamp, 1234);
        assert_eq!(message.session_title.as_deref(), Some("Local title"));
        assert_eq!(message.model_id, "physical-model");
        assert_eq!(message.cost_source, CostSource::Unknown);
        assert!(!state.reconcile(&mut message, None));
        assert!(state.remaining(None).is_empty());
    }

    #[test]
    fn source_filters_keep_gateway_only_and_exclude_uncertain_overlap() {
        let (_file, mut state) = ledger(ROW, &["magpie"]);
        assert_eq!(state.remaining(None)[0].tokens.total(), 133363);
        let (_file, mut state) = ledger(ROW, &[]);
        let mut unknown = UnifiedMessage::new("claude", "m", "p", "s", 1, Default::default(), 0.0);
        assert!(state.reconcile(&mut unknown, None));
        assert!(state.remaining(None).is_empty());
        assert!(state.warnings()[0].contains("133363 tokens"));
        let (_file, mut state) = ledger(ROW, &["codex", "magpie"]);
        assert_eq!(state.remaining(None).len(), 1);
    }

    #[test]
    fn gateway_metadata_keeps_native_session_and_provider() {
        let row = ROW.replace("\"agent\":\"claude\"", "\"agent\":\"claude\",\"provider\":\"vendor\",\"session\":\"route-session\",\"native_session\":\"native-session\"");
        let (_file, mut state) = ledger(&row, &["magpie"]);
        let messages = state.remaining(None);
        assert_eq!(messages[0].session_id, "native-session");
        assert_eq!(messages[0].provider_id, "vendor");
    }

    #[test]
    fn reasoning_is_output_subset_and_cache_is_independent() {
        let (_file, mut state) = ledger(
            r#"{"t":"2026-10-18T00:00:00Z","model":"m","in":10,"out":8,"reasoning":20,"cache_read":3,"cache_write":4,"cache_write_1h":9,"response_id":"resp_demo"}"#,
            &["magpie"],
        );
        let messages = state.remaining(None);
        assert_eq!(
            messages[0].tokens,
            TokenBreakdown {
                input: 10,
                output: 0,
                reasoning: 8,
                cache_read: 3,
                cache_write: 4,
                cache_write_1h: 4
            }
        );
        assert_eq!(messages[0].tokens.total(), 25);
    }

    #[test]
    fn repeated_metadata_is_duplicate_but_same_id_retry_is_not() {
        let rows = format!("{ROW}\n{ROW}\n{}", ROW.replace("02:50:24", "02:50:25"));
        let (_file, mut state) = ledger(&rows, &["magpie"]);
        assert_eq!(state.remaining(None).len(), 2);
    }

    #[test]
    fn gateway_only_keeps_same_response_attempts_with_different_usage() {
        let rows = format!(
            "{ROW}\n{}",
            ROW.replace("\"agent\":\"claude\"", "\"agent\":\"magpie\",\"attempt\":2")
                .replace("67878", "10")
        );
        let (_file, mut state) = ledger(&rows, &["magpie"]);
        state.ambiguous_responses.insert("msg_demo".into());
        let messages = state.remaining(None);
        assert_eq!(messages.len(), 2);
        assert_eq!(
            messages.iter().map(|m| m.tokens.total()).sum::<i64>(),
            198858
        );
        assert!(state.warnings().is_empty());

        let (_file, mut mixed) = ledger(&rows, &["claude", "magpie"]);
        let mut local = UnifiedMessage::new_with_dedup(
            "claude",
            "m",
            "p",
            "s",
            1,
            Default::default(),
            0.0,
            Some("message:msg_demo".into()),
        );
        assert!(mixed.reconcile(&mut local, None));
        assert!(mixed.remaining(None).is_empty());
        assert!(mixed.warnings()[0].contains("2 rows"));
    }

    #[test]
    fn aside_length_prefixed_response_is_not_assumed_to_be_pi_identity() {
        let row = ROW.replace("\"agent\":\"claude\"", "\"agent\":\"aside\"");
        let (_file, mut state) = ledger(&row, &[]);
        let mut local = UnifiedMessage::new_with_dedup(
            "aside",
            "m",
            "p",
            "s",
            1,
            Default::default(),
            0.0,
            Some("aside:response:6:openai:msg_demo".into()),
        );
        assert!(state.reconcile(&mut local, None));
        assert!(state.remaining(None).is_empty());
        assert!(state.warnings()[0].contains("133363 tokens"));
    }

    #[test]
    fn missing_identity_and_malformed_rows_are_visible() {
        let (_file, mut state) = ledger(
            "{\"t\":\"2026-10-18T00:00:00Z\",\"model\":\"m\",\"in\":5,\"out\":2}\n{bad",
            &[],
        );
        assert!(state.remaining(None).is_empty());
        assert_eq!(state.warnings().len(), 2);
        assert!(state.warnings()[1].contains("7 tokens"));
        let (_file, mut gateway_only) = ledger(
            "{\"t\":\"2026-10-18T00:00:00Z\",\"model\":\"m\",\"in\":5,\"out\":2}",
            &["magpie"],
        );
        assert_eq!(gateway_only.remaining(None)[0].tokens.total(), 7);
        assert!(gateway_only.warnings().is_empty());
    }

    #[test]
    fn response_alias_is_limited_and_pi_uses_response_identity() {
        let row = ROW.replace("msg_demo", "msg_resp_demo");
        let (_file, mut state) = ledger(&row, &[]);
        let mut message = UnifiedMessage::new_with_dedup(
            "pi",
            "alias",
            "openai",
            "s",
            1,
            Default::default(),
            0.0,
            Some("pi:response:resp_demo".into()),
        );
        assert!(state.reconcile(&mut message, None));
        assert_eq!(message.tokens.total(), 133363);
        assert_ne!(canonical_response_id("rid_demo"), "resp_demo");
    }

    #[test]
    fn fallback_usage_key_does_not_supply_a_response_id() {
        let mut message = UnifiedMessage::new(
            "codex",
            "group/auto",
            "openai",
            "session",
            1,
            TokenBreakdown::default(),
            0.0,
        );
        message.dedup_key = Some("codex:usage-record:session:123:500:40:200:10".into());
        assert_eq!(codex_response_id(&message), None);
        message.dedup_key = Some("codex:usage-record:session:resp-123".into());
        assert_eq!(codex_response_id(&message), Some("resp-123"));
    }

    #[test]
    fn omp_response_id_extraction() {
        let mut message = UnifiedMessage::new(
            "omp",
            "auto",
            "omp",
            "session",
            1,
            TokenBreakdown::default(),
            0.0,
        );
        message.dedup_key = Some("omp:response:resp-omp-42".into());
        assert_eq!(omp_response_id(&message), Some("resp-omp-42"));

        message.dedup_key = Some("omp:message:b2:12345:omp:auto:10:20:0:0".into());
        assert_eq!(omp_response_id(&message), None);

        message.client = "codex".into();
        message.dedup_key = Some("omp:response:resp-omp-42".into());
        assert_eq!(omp_response_id(&message), None);

        message.client = "omp".into();
        message.model_attribution_conflicted = true;
        assert_eq!(omp_response_id(&message), None);
    }

    #[test]
    fn duplicate_omp_client_candidates_are_rejected() {
        let temp_home = tempfile::TempDir::new().unwrap();
        let ledger_dir = temp_home.path().join(".config/magpie");
        std::fs::create_dir_all(&ledger_dir).unwrap();
        std::fs::write(
            ledger_dir.join("usage.jsonl"),
            r#"{"agent":"omp","response_id":"dup-resp","provider":"anthropic","served":"claude-sonnet-4-5","req":"group/auto","in":100,"out":50,"status":200}"#
        ).unwrap();

        let mut msg1 = UnifiedMessage::new(
            "omp",
            "group/auto",
            "omp",
            "session-1",
            1,
            TokenBreakdown {
                input: 100,
                output: 50,
                ..Default::default()
            },
            0.0,
        );
        msg1.dedup_key = Some("omp:response:dup-resp".into());

        let mut msg2 = UnifiedMessage::new(
            "omp",
            "group/auto",
            "omp",
            "session-2",
            1,
            TokenBreakdown {
                input: 100,
                output: 50,
                ..Default::default()
            },
            0.0,
        );
        msg2.dedup_key = Some("omp:response:dup-resp".into());

        let mut messages = vec![msg1, msg2];
        let count =
            attribute_omp_responses(temp_home.path().to_str().unwrap(), false, &mut messages);
        assert_eq!(
            count, 0,
            "duplicate client candidates must not be attributed"
        );
        assert_eq!(messages[0].model_id, "group/auto");
        assert_eq!(messages[1].model_id, "group/auto");
    }
}
