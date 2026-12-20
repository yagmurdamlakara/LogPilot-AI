"""Batch-scoped redaction for log evidence shown to models and reviewers."""
from __future__ import annotations

from dataclasses import dataclass, field
import ipaddress
import re
from collections.abc import Mapping, Sequence
from typing import Any


_EVIDENCE_CAPABILITY = object()
_PUBLIC_BLOCK_ID = re.compile(r"^BLOCK_\d{3,}$")
_ALIAS_TOKEN = re.compile(r"\b(?P<kind>BLOCK|IP|USER|PATHSEG|IDENTIFIER)_(?P<number>\d+)\b")


@dataclass(frozen=True, slots=True, init=False)
class RedactedBlockEvidence:
    """Evidence value issued only by EvidenceRedactor's private capability path.

    This prevents accidental/direct construction. Python code running in-process
    can still introspect private module state or mutate objects deliberately.
    """

    public_block_id: str
    lines: tuple[str, ...]
    _capability: object = field(repr=False, compare=False)

    def __init__(self, *_args, **_kwargs) -> None:
        raise TypeError("RedactedBlockEvidence must be created by EvidenceRedactor")

    @classmethod
    def _from_redactor(
        cls,
        public_block_id: str,
        lines: tuple[str, ...],
        *,
        capability: object,
    ) -> "RedactedBlockEvidence":
        if capability is not _EVIDENCE_CAPABILITY:
            raise TypeError("Redacted evidence could not be verified")
        evidence = object.__new__(cls)
        object.__setattr__(evidence, "public_block_id", public_block_id)
        object.__setattr__(evidence, "lines", tuple(lines))
        object.__setattr__(evidence, "_capability", capability)
        return evidence


def _is_trusted_redacted_evidence(value: object) -> bool:
    """Validate issuance capability and immutable public-field shapes."""
    return (
        isinstance(value, RedactedBlockEvidence)
        and getattr(value, "_capability", None) is _EVIDENCE_CAPABILITY
        and isinstance(value.public_block_id, str)
        and _PUBLIC_BLOCK_ID.fullmatch(value.public_block_id) is not None
        and isinstance(value.lines, tuple)
        and all(isinstance(line, str) for line in value.lines)
    )


# An address may end a sentence or follow "_"; only a longer dotted number or an
# adjoining letter or digit means it is not an address.
_IPV4 = re.compile(r"(?<![A-Za-z0-9])(?<!\d\.)(?:\d{1,3}\.){3}\d{1,3}(?![A-Za-z0-9])(?!\.\d)")
_IPV6 = re.compile(r"(?<![\w:])(?:[0-9A-Fa-f]{0,4}:){2,}[0-9A-Fa-f:.]{0,}(?![\w:])")
_BLOCK_TOKEN = re.compile(r"(?<![A-Za-z0-9_])blk_-?\d+(?![A-Za-z0-9_])")
_DOTTED = re.compile(r"(?<![\w.])(?:[A-Za-z0-9](?:[A-Za-z0-9-]{0,61}[A-Za-z0-9])?\.)+[A-Za-z]{2,}(?![\w])")
_USER_PATH = re.compile(r"(?P<prefix>/(?:user|home)/)(?P<user>[^/\s,:;]+)")
# \w takes non-ASCII names too, and \u0300-\u036f their decomposed accents;
# "=", "+" and "%" occur in partition directories.
_ABS_PATH = re.compile(r"(?<![\w])(?:/[\w\u0300-\u036f.~=+%-]+){2,}")
# NameNode audit fields. "via <name> (auth:" is the real user behind a proxy user.
_AUDIT_USERS = re.compile(r"(?:(?<![A-Za-z0-9_])ugi=|\bvia (?=[^\s;()]+ \(auth:))(?P<names>[^\s;()]+)")
_PERMISSION_OWNER = re.compile(
    r"(?<![A-Za-z0-9_])perm=(?P<owner>[^\s:,;]+):(?P<group>[^\s:,;]+)(?=:[rwxsStT-]{9})"
)
# An address without a dot; "name@host" in general is left alone because Java
# prints objects as "ClassName@hash".
_LOCAL_ADDRESS = re.compile(r"(?i)(?<![\w.+-])(?P<user>[\w.+-]+)(?=@localhost(?![\w-])(?!\.\w))")
# The same audit user written as JSON ("ugi": "name"), plain or backslash-escaped.
_JSON_UGI = re.compile(
    r"(?i)(?P<prefix>(?<![A-Za-z0-9_])\\*[\"']ugi\\*[\"']\s*:\s*\\*[\"'])(?P<names>[^\s;()\"'\\]+)"
)
# A free-form owner field. The known constant values are kept by user_alias. A
# dot inside the name belongs to it; a sentence-ending dot does not.
_OWNER_FIELD = re.compile(
    r"(?i)(?P<prefix>(?<![A-Za-z0-9_.-])owner=)(?P<name>[^\s,;:()\"'}\].]+(?:\.+[^\s,;:()\"'}\].]+)*)"
)
# A login in an explicit remote-connection command (ssh, scp, sftp, rsync or an
# ssh:// or sftp:// URL), up to the end of that command. "user@host" in general is
# left alone because Java prints objects as "ClassName@hash".
_REMOTE_COMMAND = re.compile(r"(?i)(?<![\w.-])(?:ssh|scp|sftp|rsync)(?=\s|://)[^;|&\n]*")
# A host made only of hex digits is a Java object hash, not a host.
_REMOTE_LOGIN = re.compile(r"(?<![\w.+-])(?P<user>[\w.+-]+)(?=@(?![0-9A-Fa-f]+(?![\w.-]))[A-Za-z0-9])")
# Names that carry no identity and keep their meaning.
_PUBLIC_NAMES = frozenset({"supergroup", "null"})
_LEVEL = re.compile(r"^\s*\d{6}\s+\d{6}(?:\s+\d+)?\s+(?:INFO|WARN|ERROR|DEBUG|FATAL)\s+(?P<logger>[\w.$]+)")
_EMAIL = re.compile(r"(?<![\w.+-])[\w.+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}(?![\w.-])")
# Also with forward slashes; "x://" is a URL scheme, not a drive.
_WINDOWS_PATH = re.compile(r"(?i)(?<![\w])[A-Z]:(?:\\|/(?!/))[^\s<>:\"|?*]*")
_SECRET_NAME = (
    r"(?:password|passwd|pwd|token|credentials?|api[_-]?key|private[_-]?key"
    r"|secret(?:[_-]?access[_-]?key)?)"
)
_CREDENTIAL_ASSIGNMENT = re.compile(
    # The name may be prefixed (access_token, accessToken) and quoted or
    # backslash-escaped (JSON inside a string). Also XML elements and options.
    rf"(?i)(?:{_SECRET_NAME}(?:\\*[\"'])?\s*[:=]\s*[^\s,;]+"
    rf"|<[\w:.-]*{_SECRET_NAME}>\s*[^<\s]"
    rf"|(?<![\w-])--[\w-]*{_SECRET_NAME}\s+[^\s-]"
    # "password is <value>", but not a statement about the password.
    r"|(?:password|passwd)\s+is\s+(?!(?:not|required|missing|empty|incorrect|invalid"
    r"|wrong|disabled|enabled|expired|set|unset|null)\b)\S)"
)
# Server and share after a boundary. A one-character server name is left out so
# that escaped text such as \\n\\t or \\d+\\. is not taken for a share.
_UNC_PATH = re.compile(r"(?<![^\s\"'=(\[{,:<>])\\{2,}[\w$.-]{2,}\\+[\w$.-]+")
# Dotted names that are not hosts: the NameNode event after "BLOCK*"/"DIR*"
# and the source file of a Java stack frame.
_HDFS_EVENT = re.compile(r"\b(?:BLOCK|DIR)\* (NameSystem\.[A-Za-z]+)(?![\w.-])")
_STACK_SOURCE = re.compile(r"\bat\s+[\w.$<>]+\(([A-Za-z_$][\w$]*\.java):\d+\)")
# Hadoop configuration keys. The suffixes are not top-level domains, so a key
# of this shape is not a host name.
_CONFIG_KEY = re.compile(
    r"(?<![\w.@/-])(?:dfs|hadoop|fs|ipc|io|mapred|mapreduce|yarn)(?:\.[a-z0-9-]+)*"
    r"\.(?:enable|enabled|interval|lifetime|timeout|size|replication|dir)(?![\w-])(?!\.\w)"
)
# Sentences that only name the scheme. The line must end right after them, so no
# value can follow; a line that mentions "authorization" is never exempt.
_AUTH_PROSE = re.compile(
    r"(?i)\b(?:basic\s+authentication|basic\s+block\s+reports?)"
    r"(?:\s+(?:is\s+|was\s+)?(?:enabled|disabled|required|failed|succeeded|not\s+supported))?"
    r"\s*\.?\s*$"
)
# The shell working directory. Upper case and a known root only: "pwd=..." and
# "PWD=<anything else>" are still treated as a password.
_PWD_DIRECTORY = re.compile(
    r"(?<![A-Za-z0-9_])(?:OLD)?PWD=(?=/(?:home|user|tmp|var|opt|usr|srv|mnt|data|hadoop)"
    r"(?:/[\w.~-]+)*(?=$|[\s;,]))"
)
_AUTH_HEADER = re.compile(r"(?i)\b(?:authorization\s*:\s*)?(?:bearer|basic)\s+[A-Za-z0-9._~+/-]+=*")


def _valid_ip(token: str) -> bool:
    try:
        ipaddress.ip_address(token)
        return True
    except ValueError:
        return False


class EvidenceRedactor:
    """Create deterministic aliases scoped to one explicitly ordered batch.

    After ``redact_batch`` the same instance can redact model-produced text using
    the batch's private alias tables. Callers should create one instance per batch.

    Limit: a host name without a dot (for example ``datanode17``) cannot be told
    apart from an ordinary word and is not redacted.
    Likewise a share on a one-character server name is not treated as a UNC path.
    """

    def __init__(self) -> None:
        self._alias_maps: dict[str, dict[str, str]] | None = None

    def _alias(self, kind: str, value: str) -> str:
        if self._alias_maps is None:
            raise RuntimeError("redact_batch must initialize this redaction scope first")
        table = self._alias_maps[kind]
        if value not in table:
            table[value] = self._next_alias(kind, table)
        return table[value]

    def clear(self) -> None:
        """Release raw value-to-alias mappings after their short-lived scope ends."""
        if self._alias_maps is not None:
            for table in self._alias_maps.values():
                table.clear()
        self._alias_maps = None

    @staticmethod
    def _next_alias(kind: str, table: Mapping[str, str]) -> str:
        used = [
            int(match.group("number"))
            for value in table.values()
            if (match := _ALIAS_TOKEN.fullmatch(value))
            and match.group("kind") == kind
        ]
        return f"{kind}_{max(used, default=0) + 1:03d}"

    @staticmethod
    def _reject_unsupported_sensitive_text(text: str) -> None:
        # Each exemption removes only the harmless words from the text one
        # check sees; every other check still sees the whole line.
        assignment_text = _PWD_DIRECTORY.sub("", text)
        header_text = text if "authorization" in text.lower() else _AUTH_PROSE.sub("", text)
        if (
            _EMAIL.search(text)
            or _WINDOWS_PATH.search(text)
            or _UNC_PATH.search(text)
            or _CREDENTIAL_ASSIGNMENT.search(assignment_text)
            or _AUTH_HEADER.search(header_text)
        ):
            raise ValueError("Text contains a sensitive pattern outside the configured redactor coverage")

    def redact_batch(
        self,
        evidence_by_source_id: Mapping[str, Sequence[str]],
        *,
        source_order: Sequence[str],
    ) -> tuple[RedactedBlockEvidence, ...]:
        if len(source_order) != len(set(source_order)):
            raise ValueError("source_order contains duplicate identifiers")
        if set(source_order) != set(evidence_by_source_id):
            raise ValueError("source_order must cover exactly the supplied evidence")
        if any(not isinstance(source_id, str) or not source_id for source_id in source_order):
            raise ValueError("source identifiers must be nonempty strings")

        maps: dict[str, dict[str, str]] = {kind: {} for kind in ("BLOCK", "IP", "USER", "PATHSEG", "IDENTIFIER")}

        def alias(kind: str, value: str) -> str:
            table = maps[kind]
            if value not in table:
                table[value] = self._next_alias(kind, table)
            return table[value]

        # Preserve aliases already present in input and reserve their numbers so
        # newly encountered values cannot claim an existing public alias.
        for source_id in source_order:
            for line in evidence_by_source_id[source_id]:
                for match in _ALIAS_TOKEN.finditer(str(line)):
                    kind, number = match.group("kind"), int(match.group("number"))
                    reserved = f"{kind}_{number:03d}"
                    if reserved not in maps[kind].values():
                        maps[kind][f"\0reserved:{reserved}"] = reserved

        for source_id in source_order:
            alias("BLOCK", source_id)
        # Pre-register referenced HDFS block IDs in source order so the same
        # block token receives one alias wherever it appears in this scope.
        for source_id in source_order:
            for line in evidence_by_source_id[source_id]:
                for match in _BLOCK_TOKEN.finditer(str(line)):
                    alias("BLOCK", match.group())
        self._alias_maps = maps
        output: list[RedactedBlockEvidence] = []
        for source_id in source_order:
            public_id = maps["BLOCK"][source_id]
            safe_lines_list = []
            for line in evidence_by_source_id[source_id]:
                text = str(line)
                self._reject_unsupported_sensitive_text(text)
                text = self._replace_block_ids(text, maps["BLOCK"])
                safe_lines_list.append(self._redact_line(text, alias))
            safe_lines = tuple(safe_lines_list)
            output.append(RedactedBlockEvidence._from_redactor(
                public_block_id=public_id,
                lines=safe_lines,
                capability=_EVIDENCE_CAPABILITY,
            ))
        return tuple(output)

    def redact_additional_texts(self, texts: Sequence[str]) -> tuple[str, ...]:
        """Redact generated text with the alias scope from the preceding batch.

        This keeps model output aliases consistent with source evidence without
        exposing the private value-to-alias tables to callers.
        """
        if self._alias_maps is None:
            raise RuntimeError("redact_batch must initialize this redaction scope first")
        normalized = tuple(str(text) for text in texts)
        for text in normalized:
            self._reject_unsupported_sensitive_text(text)
            for match in _BLOCK_TOKEN.finditer(text):
                self._alias("BLOCK", match.group())
        return tuple(
            self._redact_line(
                self._replace_block_ids(text, self._alias_maps["BLOCK"]),
                self._alias,
            )
            for text in normalized
        )

    def redact_additional_value(self, value: Any) -> tuple[Any, int]:
        """Redact every string leaf in a structured model result.

        The returned count is the number of string values changed. Mapping keys
        and non-string values are preserved because result schemas define them.
        """
        if isinstance(value, str):
            redacted = self.redact_additional_texts((value,))[0]
            return redacted, int(redacted != value)
        if isinstance(value, list):
            output = []
            changed = 0
            for item in value:
                safe_item, item_changed = self.redact_additional_value(item)
                output.append(safe_item)
                changed += item_changed
            return output, changed
        if isinstance(value, tuple):
            output = []
            changed = 0
            for item in value:
                safe_item, item_changed = self.redact_additional_value(item)
                output.append(safe_item)
                changed += item_changed
            return tuple(output), changed
        if isinstance(value, dict):
            output = {}
            changed = 0
            for key, item in value.items():
                safe_item, item_changed = self.redact_additional_value(item)
                output[key] = safe_item
                changed += item_changed
            return output, changed
        return value, 0

    @staticmethod
    def _replace_block_ids(text: str, aliases: Mapping[str, str]) -> str:
        for raw_id, block_alias in aliases.items():
            text = re.sub(
                rf"(?<![A-Za-z0-9_]){re.escape(raw_id)}(?![A-Za-z0-9_])",
                block_alias,
                text,
            )
        return text

    @staticmethod
    def _redact_line(line: str, alias) -> str:
        text = str(line)

        def user_alias(name: str) -> str:
            if name in _PUBLIC_NAMES or re.fullmatch(r"USER_\d+", name):
                return name
            return alias("USER", name)

        def alias_names(names: str) -> str:
            return ",".join(user_alias(name) if name else name for name in names.split(","))

        text = _AUDIT_USERS.sub(
            lambda m: m.group()[: m.start("names") - m.start()] + alias_names(m.group("names")),
            text,
        )
        text = _JSON_UGI.sub(lambda m: m.group("prefix") + alias_names(m.group("names")), text)
        text = _PERMISSION_OWNER.sub(
            lambda m: f"perm={user_alias(m.group('owner'))}:{user_alias(m.group('group'))}", text,
        )
        text = _OWNER_FIELD.sub(lambda m: m.group("prefix") + user_alias(m.group("name")), text)
        text = _LOCAL_ADDRESS.sub(lambda m: user_alias(m.group("user")), text)
        text = _REMOTE_COMMAND.sub(
            lambda command: _REMOTE_LOGIN.sub(lambda m: user_alias(m.group("user")), command.group()),
            text,
        )
        text = _IPV4.sub(lambda m: alias("IP", m.group()) if _valid_ip(m.group()) else m.group(), text)
        def replace_ipv6(match: re.Match[str]) -> str:
            # The pattern also takes a sentence-ending dot; keep it outside.
            token = match.group().rstrip(".")
            if not _valid_ip(token):
                return match.group()
            return alias("IP", token) + match.group()[len(token):]

        text = _IPV6.sub(replace_ipv6, text)
        def replace_user(match: re.Match[str]) -> str:
            user = match.group("user")
            if re.fullmatch(r"USER_\d+", user):
                return match.group()
            return match.group("prefix") + alias("USER", user)

        text = _USER_PATH.sub(replace_user, text)

        def replace_path(match: re.Match[str]) -> str:
            parts = match.group().split("/")
            if len(parts) > 2 and parts[1] in ("user", "home") and re.fullmatch(r"USER_\d+", parts[2]):
                tail = [
                    part if re.fullmatch(r"(?:BLOCK|IP|USER|PATHSEG|IDENTIFIER)_\d+", part)
                    else alias("PATHSEG", part) if part not in ("", ".", "..") else part
                    for part in parts[3:]
                ]
                return f"/{parts[1]}/{parts[2]}" + ("/" + "/".join(tail) if tail else "")
            return "/" + "/".join(
                part if re.fullmatch(r"(?:BLOCK|IP|USER|PATHSEG|IDENTIFIER)_\d+", part)
                else alias("PATHSEG", part) if part not in ("", ".", "..") else part
                for part in parts[1:]
            )

        text = _ABS_PATH.sub(replace_path, text)
        # Recompute Java-protected ranges after earlier replacements; placeholders
        # are excluded by the dotted-token pattern's word-boundary rules.
        header = _LEVEL.search(text)
        protected = []
        if header:
            logger = header.group("logger")
            logger_tail = logger.split(".", 1)[-1]
            if any(char.isupper() for char in logger_tail):
                protected.append((header.start("logger"), header.end("logger")))
        protected.extend(m.span(1) for m in re.finditer(r"\bat\s+([\w.$]+)\([^)]*\)", text))
        protected.extend(m.span() for m in re.finditer(r"\b(?:org\.apache|org\.slf4j|java|javax|com\.sun|sun|org\.codehaus|org\.eclipse)(?:\.[\w$]+)+", text))

        for pattern in (_HDFS_EVENT, _STACK_SOURCE):
            protected.extend(m.span(1) for m in pattern.finditer(text))
        protected.extend(m.span() for m in _CONFIG_KEY.finditer(text))

        def replace_dotted(match: re.Match[str]) -> str:
            token = match.group()
            if any(start <= match.start() and match.end() <= end for start, end in protected):
                return token
            return alias("IDENTIFIER", token)

        return _DOTTED.sub(replace_dotted, text)
