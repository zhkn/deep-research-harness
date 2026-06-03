"""Evidence source registry helpers.

证据来源注册表辅助函数。
"""

from __future__ import annotations

import logging
import re
from urllib.parse import urlparse

from core.shared_utils import load_json_relaxed
from evidence.coverage import is_valid_http_url, normalize_source_url
from report.citations import extract_doi_identifier, extract_patent_identifier

logger = logging.getLogger("DeepResearch")


def extract_markdown_label(source: str) -> str:
    """Extract a Markdown link label from source text.

    从 Markdown 链接形式的来源文本中提取 label。
    """

    if not source:
        return ""
    match = re.search(r"\[([^\]]+)\]\(https?://", source)
    return match.group(1).strip() if match else ""


def build_source_registry(facts: list[dict]) -> list[dict]:
    """Build a source registry from evidence facts.

    从 evidence facts 构建来源注册表。
    """

    registry = []
    seen = set()
    for fact in facts:
        source = str(fact.get("source", "")).strip()
        if not source:
            continue
        normalized_url = normalize_source_url(source)
        if normalized_url and is_valid_http_url(normalized_url):
            if normalized_url in seen:
                continue
            seen.add(normalized_url)
            label = extract_markdown_label(source)
            if not label:
                doi = extract_doi_identifier(source)
                patent_id = extract_patent_identifier(source)
                if doi:
                    label = f"DOI:{doi}"
                elif patent_id:
                    label = patent_id
                elif normalized_url != source:
                    label = source[:160]
                else:
                    label = urlparse(normalized_url).netloc or normalized_url
            registry.append({"label": label, "url": normalized_url, "type": "web"})
        else:
            if source in seen:
                continue
            seen.add(source)
            registry.append({"label": source, "url": "", "type": "internal"})
    return registry


def normalize_target_text(text: str) -> str:
    """Normalize target text for lightweight containment checks.

    规范化目标文本，供轻量包含判断使用。
    """

    return re.sub(r"[\s\(\)（）]", "", text).lower()


def is_target_related(text: str, target_keywords: list[str] | None = None) -> bool:
    """Check if text is related to configured target keywords.

    判断文本是否匹配目标关键词；未提供关键词时默认相关。
    """

    keywords = target_keywords or []
    if not keywords:
        return True
    normalized = normalize_target_text(text)
    return any(keyword for keyword in keywords if keyword in normalized)


def extract_registry_from_notes(
    notes_text: str,
    target_keywords: list[str] | None = None,
) -> list[dict]:
    """Extract source registry entries from raw notes text.

    从 notes 文本里的 SOURCE_REGISTRY 或 URL 行提取来源注册表。
    """

    if not notes_text:
        return []
    registry = {}
    internal_whitelist = {"[Internal Data]"}
    keywords = target_keywords or []

    def add_entry(url: str, label: str, context: str = "") -> None:
        context_text = context or label or url
        if keywords and not is_target_related(context_text, keywords):
            if label not in internal_whitelist:
                return
        normalized = normalize_source_url(url)
        if normalized and is_valid_http_url(normalized):
            if normalized not in registry:
                registry[normalized] = {
                    "label": label or urlparse(normalized).netloc or normalized,
                    "url": normalized,
                    "type": "web",
                }
            else:
                if label and len(label) > len(registry[normalized]["label"]):
                    registry[normalized]["label"] = label
        elif label:
            key = f"internal::{label}"
            if key not in registry:
                registry[key] = {"label": label, "url": "", "type": "internal"}

    registry_match = re.search(
        r"<SOURCE_REGISTRY>(.*?)</SOURCE_REGISTRY>",
        notes_text,
        re.S,
    )
    if registry_match:
        registry_items = load_json_relaxed(registry_match.group(1).strip())
        if isinstance(registry_items, list):
            for item in registry_items:
                url = str(item.get("url", "")).strip()
                label = str(item.get("title", "") or item.get("label", "")).strip()
                add_entry(url, label, f"{label} {url}")
        elif registry_match.group(1).strip():
            logger.warning("解析 SOURCE_REGISTRY 失败，回退到逐行 URL 提取")

    for line in notes_text.splitlines():
        if "http" not in line:
            continue
        if "|" in line:
            parts = [p.strip() for p in line.split("|")]
            label = parts[0].lstrip("-").strip() if parts else ""
            urls = [part for part in parts if "http" in part]
            for url in urls:
                add_entry(url, label, line)
            continue
        for url in re.findall(r"https?://[^\s\)\]\}]+", line):
            add_entry(url, "", line)

    return list(registry.values())


def merge_source_registries(*registries: list[dict]) -> list[dict]:
    """Merge source registries while deduplicating normalized URLs.

    合并多个来源注册表，并按规范化 URL 去重。
    """

    merged = []
    url_index = {}
    internal_seen = set()
    for registry in registries:
        for item in registry:
            url = str(item.get("url", "")).strip()
            label = str(item.get("label", "")).strip()
            if url:
                normalized = normalize_source_url(url)
                if not normalized or not is_valid_http_url(normalized):
                    continue
                if normalized not in url_index:
                    entry = {
                        "label": label or urlparse(normalized).netloc or normalized,
                        "url": normalized,
                        "type": "web",
                    }
                    url_index[normalized] = entry
                    merged.append(entry)
                else:
                    if label and len(label) > len(
                        url_index[normalized].get("label", "")
                    ):
                        url_index[normalized]["label"] = label
            else:
                if not label:
                    continue
                key = f"internal::{label}"
                if key in internal_seen:
                    continue
                internal_seen.add(key)
                merged.append({"label": label, "url": "", "type": "internal"})
    return merged
