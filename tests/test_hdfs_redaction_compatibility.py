"""HDFS compatibility of the evidence redactor, on synthetic lines only.

Three kinds of expectation appear here, and each test name says which one:

* required behaviour: exact redacted text, or fail-closed rejection;
* ``documented_limit``: behaviour kept on purpose, pinned so a change is noticed;
* strict ``xfail``: a known false positive or false negative that is not fixed.
  It turns into a failure once fixed, so the marker cannot go stale.
"""
from __future__ import annotations

import json
import re
import socket
import traceback
import unicodedata

import pytest

import scripts.retry_failed_week3_llm_blocks as retry_runner
import scripts.run_token_limit_experiment as experiment_runner
from src import privacy
from src.llm.analyzer import HDFSLogAnalyzer
from src.privacy import EvidenceRedactor

SOURCE_ID = "blk_-100"
REJECTION = "Text contains a sensitive pattern outside the configured redactor coverage"
HEADER = "081109 203518 143 INFO "
SECRET = "Zq9SynthValue"


@pytest.fixture(autouse=True)
def no_network(monkeypatch):
    def refuse(*_args, **_kwargs):
        raise AssertionError("these tests must not open a connection")

    monkeypatch.setattr(socket.socket, "connect", refuse)


def redact(*lines: str) -> tuple[str, ...]:
    [evidence] = EvidenceRedactor().redact_batch({SOURCE_ID: list(lines)}, source_order=(SOURCE_ID,))
    return evidence.lines


def outcome(line: str) -> str:
    try:
        return redact(line)[0]
    except ValueError as error:
        assert str(error) == REJECTION
        return "REJECTED"


# --- safe HDFS lines: accepted, meaning kept, identifiers aliased -----------

SAFE_WITH_HEADER = {
    "receiving": (
        "dfs.DataNode$DataXceiver: Receiving block blk_-100 src: /10.250.19.102:54106 dest: /10.250.19.102:50010",
        "dfs.DataNode$DataXceiver: Receiving block BLOCK_001 src: /IP_001:54106 dest: /IP_001:50010",
    ),
    "received": (
        "dfs.DataNode$PacketResponder: Received block blk_-100 of size 67108864 from /10.250.10.6",
        "dfs.DataNode$PacketResponder: Received block BLOCK_001 of size 67108864 from /IP_001",
    ),
    "transmitted": (
        "dfs.DataNode$DataTransfer: 10.250.19.102:50010:Transmitted block blk_-100 to /10.250.10.6:50010",
        "dfs.DataNode$DataTransfer: IP_001:50010:Transmitted block BLOCK_001 to /IP_002:50010",
    ),
    "replication_thread": (
        "dfs.DataNode: 10.250.19.102:50010 Starting thread to transfer block blk_-100 to 10.250.10.6:50010, 10.250.14.224:50010",
        "dfs.DataNode: IP_001:50010 Starting thread to transfer block BLOCK_001 to IP_002:50010, IP_003:50010",
    ),
    "replicate_request": (
        "dfs.FSNamesystem: BLOCK* ask 10.250.14.224:50010 to replicate blk_-100 to datanode(s) 10.251.215.16:50010",
        "dfs.FSNamesystem: BLOCK* ask IP_001:50010 to replicate BLOCK_001 to datanode(s) IP_002:50010",
    ),
    "invalidation_request": (
        "dfs.FSNamesystem: BLOCK* ask 10.250.14.224:50010 to delete  blk_-100 blk_-200",
        "dfs.FSNamesystem: BLOCK* ask IP_001:50010 to delete  BLOCK_001 BLOCK_002",
    ),
    "deleted": (
        "dfs.FSDataset: Deleting block blk_-100 file /mnt/hadoop/dfs/current/blk_-100",
        "dfs.FSDataset: Deleting block BLOCK_001 file /PATHSEG_001/PATHSEG_002/PATHSEG_003/PATHSEG_004/BLOCK_001",
    ),
    "serve_exception": (
        "dfs.DataNode: DatanodeRegistration(10.250.14.224:50010, storageID=DS-1, infoPort=50075):Got exception while serving blk_-100 to /10.251.215.16:",
        "dfs.DataNode: DatanodeRegistration(IP_001:50010, storageID=DS-1, infoPort=50075):Got exception while serving BLOCK_001 to /IP_002:",
    ),
    "heartbeat": (
        "datanode.DataNode: Sending heartbeat to namenode.example.internal/10.0.0.1:9000",
        "datanode.DataNode: Sending heartbeat to IDENTIFIER_001/IP_001:9000",
    ),
    "add_stored_block": (
        "dfs.FSNamesystem: BLOCK* NameSystem.addStoredBlock: blockMap updated: 10.0.0.1:50010 is added to blk_-100",
        "dfs.FSNamesystem: BLOCK* NameSystem.addStoredBlock: blockMap updated: IP_001:50010 is added to BLOCK_001",
    ),
    "allocate_block": (
        "dfs.FSNamesystem: BLOCK* NameSystem.allocateBlock: /user/alice/part. blk_-100",
        "dfs.FSNamesystem: BLOCK* NameSystem.allocateBlock: /user/USER_001/PATHSEG_001 BLOCK_001",
    ),
    "delete_event": (
        "dfs.FSNamesystem: BLOCK* NameSystem.delete: blk_-100 is added to invalidSet of 10.0.0.1:50010",
        "dfs.FSNamesystem: BLOCK* NameSystem.delete: BLOCK_001 is added to invalidSet of IP_001:50010",
    ),
    **{
        name: (line, line)
        for name, line in {
            "block_report": "datanode.DataNode: BlockReport of 1204 blocks got processed in 15 msecs",
            "token_keys_set": "block.BlockTokenSecretManager: Setting block keys",
            "token_keys_update": "block.BlockTokenSecretManager: Updating block token keys",
            "delegation_token_thread": "delegation.AbstractDelegationTokenSecretManager: Starting expired delegation token remover thread",
            "token_disabled": "dfs.DataNode: block token is disabled",
            "secret_in_prose": "dfs.NameNode: the secret key rotation interval is 600 minutes",
            "password_in_prose": "dfs.NameNode: password authentication is off",
        }.items()
    },
}


@pytest.mark.parametrize(("raw", "expected"), SAFE_WITH_HEADER.values(), ids=SAFE_WITH_HEADER)
def test_safe_hdfs_event_keeps_logger_and_meaning(raw, expected):
    assert outcome(HEADER + raw) == HEADER + expected


SAFE_PLAIN = {
    "io_exception": ("java.io.IOException: Connection reset by peer",) * 2,
    "cause": ("Caused by: java.net.SocketTimeoutException: 480000 millis timeout",) * 2,
    "native_frame": ("\tat sun.nio.ch.FileDispatcher.read0(Native Method)",) * 2,
    "class_name": ("class org.apache.hadoop.hdfs.DFSClient",) * 2,
    "stack_source_file": ("\tat org.apache.hadoop.dfs.DataXceiver.writeBlock(DataXceiver.java:250)",) * 2,
    "stack_constructor": ("\tat org.apache.hadoop.security.token.Token.<init>(Token.java:52)",) * 2,
    "private_key_prose": ("private key rotation is disabled",) * 2,
    "credentials_prose": ("no credentials were supplied",) * 2,
    "password_statement": ("password is not set",) * 2,
    "access_keys": ("Exporting access keys",) * 2,
    "token_fields": ('{"token_count": 3, "secretKeyId": 7, "tokenExpiry": 0}',) * 2,
    "json_fields": (
        '{"block":"blk_-100","size":67108864,"node":"10.0.0.1"}',
        '{"block":"BLOCK_001","size":67108864,"node":"IP_001"}',
    ),
    "ipv6_link_local": ("peer fe80::1ff:fe23:4567 closed", "peer IP_001 closed"),
    "ipv6_with_port": ("peer [2001:db8::7]:50010 closed", "peer [IP_001]:50010 closed"),
    "ipv6_loopback": ("bound to ::1", "bound to IP_001"),
    "ipv6_sentence_end": ("peer 2001:db8:0:0:0:0:0:7.", "peer IP_001."),
    "ipv4_sentence_end": ("lost 10.1.2.3.", "lost IP_001."),
    "user_directory": ("/user/alice", "/user/USER_001"),
    "user_file": (
        "failed /user/alice/data/part-00000",
        "failed /user/USER_001/PATHSEG_001/PATHSEG_002",
    ),
    "hdfs_uri": (
        "open hdfs://namenode.example.internal:9000/user/alice/data failed",
        "open hdfs://IDENTIFIER_001:9000/user/USER_001/data failed",
    ),
    "temporary_directory": ("path /tmp/x", "path /PATHSEG_001/PATHSEG_002"),
    "dotted_host": ("host dn1.cluster.example down", "host IDENTIFIER_001 down"),
    "escaped_regex": (r"pattern \\d+\\.\\d+ did not match",) * 2,
    "escaped_newline": (r"escaped \\n\\t done",) * 2,
}


@pytest.mark.parametrize(("raw", "expected"), SAFE_PLAIN.values(), ids=SAFE_PLAIN)
def test_safe_line_has_exact_redaction(raw, expected):
    assert outcome(raw) == expected


def test_aliases_are_consistent_across_blocks_and_model_output():
    redactor = EvidenceRedactor()
    first, second = redactor.redact_batch(
        {
            "blk_1": ["10.0.0.1 sent blk_2 to 10.0.0.2 for /user/alice on dn1.example.internal"],
            "blk_2": ["10.0.0.2 received blk_2 from 10.0.0.1 for /user/alice on dn2.example.internal"],
        },
        source_order=("blk_1", "blk_2"),
    )
    assert first.lines == ("IP_001 sent BLOCK_002 to IP_002 for /user/USER_001 on IDENTIFIER_001",)
    assert second.lines == ("IP_002 received BLOCK_002 from IP_001 for /user/USER_001 on IDENTIFIER_002",)
    assert redactor.redact_additional_texts(
        ["blk_1 at 10.0.0.2 used dn1.example.internal; blk_3 at 10.0.0.3"]
    ) == ("BLOCK_001 at IP_002 used IDENTIFIER_001; BLOCK_003 at IP_003",)


def test_only_redacted_text_reaches_the_llm_client():
    prompts = []

    class Client:
        def generate_json_with_metadata(self, **request):
            prompts.append(request["user_prompt"])
            raise RuntimeError("stop before any response")

        def generate_json(self, **request):
            prompts.append(request["user_prompt"])
            raise RuntimeError("stop before any response")

    [evidence] = EvidenceRedactor().redact_batch(
        {SOURCE_ID: [HEADER + "dfs.DataNode: blk_-100 from 10.9.8.7 /user/alice/x"]},
        source_order=(SOURCE_ID,),
    )
    with pytest.raises(Exception):
        HDFSLogAnalyzer(client=Client()).explain_redacted_block(
            evidence=evidence, prediction=1, anomaly_score=0.9,
        )
    assert prompts and "BLOCK_001 from IP_001 /user/USER_001/PATHSEG_001" in prompts[0]
    assert not any(raw in prompts[0] for raw in ("blk_-100", "10.9.8.7", "alice"))


# --- sensitive lines: fail closed on every entry point, without echoing ------

# Each case is caught by exactly one guard; test_guard_is_what_rejects proves it.
SENSITIVE = {
    "email": ("_EMAIL", f"owner {SECRET}@example.invalid"),
    "windows_path": ("_WINDOWS_PATH", rf"failed at C:\Users\{SECRET}\service.log"),
    "unc_path": ("_UNC_PATH", rf"copy from \\server\{SECRET}"),
    "unc_ip_server": ("_UNC_PATH", rf"path=\\10.0.0.1\{SECRET}"),
    "unc_non_ascii": ("_UNC_PATH", "copy from \\\\\u015fube\\" + SECRET),
    "password": ("_CREDENTIAL_ASSIGNMENT", f"password={SECRET}"),
    "passwd": ("_CREDENTIAL_ASSIGNMENT", f"passwd: {SECRET}"),
    "api_key": ("_CREDENTIAL_ASSIGNMENT", f"api_key={SECRET}"),
    "api_key_camel": ("_CREDENTIAL_ASSIGNMENT", f"apiKey={SECRET}"),
    "secret": ("_CREDENTIAL_ASSIGNMENT", f"secret: {SECRET}"),
    "access_token_camel": ("_CREDENTIAL_ASSIGNMENT", f"accessToken={SECRET}"),
    "client_secret_camel": ("_CREDENTIAL_ASSIGNMENT", f"clientSecret={SECRET}"),
    "json_password": ("_CREDENTIAL_ASSIGNMENT", json.dumps({"password": SECRET})),
    "escaped_json_password": ("_CREDENTIAL_ASSIGNMENT", json.dumps(json.dumps({"password": SECRET}))),
    "xml_password": ("_CREDENTIAL_ASSIGNMENT", f"<password>{SECRET}</password>"),
    "command_option": ("_CREDENTIAL_ASSIGNMENT", f"tool --password {SECRET}"),
    "secret_access_key": ("_CREDENTIAL_ASSIGNMENT", f"aws_secret_access_key={SECRET}"),
    "private_key": ("_CREDENTIAL_ASSIGNMENT", f"private_key={SECRET}"),
    "private_key_camel": ("_CREDENTIAL_ASSIGNMENT", f"privateKey: {SECRET}"),
    "pwd": ("_CREDENTIAL_ASSIGNMENT", f"pwd={SECRET}"),
    "credential": ("_CREDENTIAL_ASSIGNMENT", f"credential={SECRET}"),
    "credentials_json": ("_CREDENTIAL_ASSIGNMENT", json.dumps({"credentials": SECRET})),
    "password_prose": ("_CREDENTIAL_ASSIGNMENT", f"password is {SECRET}"),
    "windows_forward_slash": ("_WINDOWS_PATH", f"failed at C:/Users/{SECRET}/service.log"),
    "windows_drive_root": ("_WINDOWS_PATH", f"open D:/{SECRET}"),
    "lower_pwd_directory": ("_CREDENTIAL_ASSIGNMENT", f"pwd=/home/{SECRET}"),
    "upper_pwd_value": ("_CREDENTIAL_ASSIGNMENT", f"PWD={SECRET}"),
    "authorization_prose": ("_AUTH_HEADER", f"Authorization: Basic {SECRET}="),
    "basic_prose_then_value": ("_AUTH_HEADER", f"Basic authentication {SECRET}"),
    "bearer": ("_AUTH_HEADER", f"Authorization: Bearer {SECRET}"),
    "basic": ("_AUTH_HEADER", f"Basic {SECRET}"),
}


def _initialized() -> EvidenceRedactor:
    redactor = EvidenceRedactor()
    redactor.redact_batch({SOURCE_ID: ["safe"]}, source_order=(SOURCE_ID,))
    return redactor


ENTRY_POINTS = {
    "batch": lambda line: redact("safe first line", line),
    "additional_texts": lambda line: _initialized().redact_additional_texts(["safe", line]),
    "additional_value": lambda line: _initialized().redact_additional_value(
        {"summary": "safe", "nested": [{"items": ("safe", line)}]}
    ),
}


def _assert_rejected_without_echo(call, capsys, caplog):
    with pytest.raises(ValueError) as caught:
        call()
    error = caught.value
    assert str(error) == REJECTION and error.args == (REJECTION,)
    assert error.__context__ is None and error.__cause__ is None
    report = "".join(traceback.format_exception(error)) + repr(error)
    output = capsys.readouterr()
    assert SECRET not in report + output.out + output.err + caplog.text


@pytest.mark.parametrize("entry", ENTRY_POINTS)
@pytest.mark.parametrize(("_guard", "line"), SENSITIVE.values(), ids=SENSITIVE)
def test_sensitive_line_fails_closed_without_echo(entry, _guard, line, capsys, caplog):
    _assert_rejected_without_echo(lambda: ENTRY_POINTS[entry](line), capsys, caplog)


@pytest.mark.parametrize(("guard", "line"), SENSITIVE.values(), ids=SENSITIVE)
def test_guard_is_what_rejects(guard, line, monkeypatch):
    """With its guard switched off the line passes, so the rejection test is not vacuous."""
    monkeypatch.setattr(privacy, guard, re.compile(r"(?!)"))
    assert redact(line)


@pytest.mark.parametrize(("guard", "line", "raw"), [
    ("_IPV4", "lost 10.1.2.3", "10.1.2.3"),
    ("_IPV6", "lost fe80::7", "fe80::7"),
    ("_ABS_PATH", "open /srv/private-name", "private-name"),
    ("_BLOCK_TOKEN", "block blk_555", "blk_555"),
    ("_DOTTED", "host dn1.cluster.example", "dn1.cluster.example"),
    ("_OWNER_FIELD", "owner=alice", "alice"),
    ("_JSON_UGI", '{"ugi":"alice"}', "alice"),
    ("_REMOTE_COMMAND", "ssh alice@datanode17", "alice"),
    ("_REMOTE_LOGIN", "ssh alice@datanode17", "alice"),
])
def test_guard_is_what_aliases(guard, line, raw, monkeypatch):
    assert raw not in redact(line)[0]
    monkeypatch.setattr(privacy, guard, re.compile(r"(?!)"))
    assert raw in redact(line)[0]


@pytest.mark.parametrize("module", [experiment_runner, retry_runner], ids=["token_limit", "retry"])
def test_runner_rejection_keeps_raw_text_out_of_errors_and_rows(module, capsys, caplog):
    rows = [{"block_id": SOURCE_ID, "log_lines": [f"password={SECRET}"]}]
    _assert_rejected_without_echo(lambda: module._redact_row_evidence(rows), capsys, caplog)
    assert "log_lines" not in rows[0]


@pytest.mark.parametrize(("line", "name"), [
    ("host NameSystem.corp.example down", "NameSystem.corp.example"),
    ("from NameSystem.internal", "NameSystem.internal"),
    ("open build.java on the server", "build.java"),
    ("meet at (build.java) now", "build.java"),
])
def test_names_outside_those_two_contexts_are_still_aliased(line, name):
    assert name not in outcome(line)


@pytest.mark.parametrize(("guard", "line", "raw"), [
    ("_AUDIT_USERS", "ugi=Zq9SynthValue cmd=open", "Zq9SynthValue"),
    ("_PERMISSION_OWNER", "perm=Zq9SynthValue:supergroup:rw-r--r--", "Zq9SynthValue"),
    ("_LOCAL_ADDRESS", "login Zq9SynthValue@localhost", "Zq9SynthValue"),
    ("_ABS_PATH", "open /srv/data/\u015fube", "\u015fube"),
])
def test_identity_guard_is_what_masks(guard, line, raw, monkeypatch):
    assert raw not in redact(line)[0]
    monkeypatch.setattr(privacy, guard, re.compile(r"(?!)"))
    assert raw in redact(line)[0]


@pytest.mark.parametrize(("guard", "line", "kept"), [
    ("_CONFIG_KEY", "dfs.block.access.token.enable=true", "dfs.block.access.token.enable"),
    ("_USER_PATH", "open /user/alice", "/user/USER_001"),
])
def test_protection_is_what_keeps_the_meaning(guard, line, kept, monkeypatch):
    assert kept in redact(line)[0]
    monkeypatch.setattr(privacy, guard, re.compile(r"(?!)"))
    assert kept not in redact(line)[0]


@pytest.mark.parametrize("line", [
    "ugi=Zq9SynthValue cmd=open",
    "perm=Zq9SynthValue:supergroup:rw-r--r--",
    "login Zq9SynthValue@localhost",
    "PWD=/home/Zq9SynthValue",
    "open /srv/data/Zq9SynthValue",
])
def test_masked_value_is_not_echoed(line, capsys, caplog):
    outputs = [
        redact(line)[0],
        _initialized().redact_additional_texts([line])[0],
        _initialized().redact_additional_value({"k": line})[0]["k"],
    ]
    seen = capsys.readouterr()
    assert SECRET not in "".join(outputs) + seen.out + seen.err + caplog.text


# --- documented limits: kept on purpose --------------------------------------

@pytest.mark.parametrize("line", [
    "dfs.NameNode: Token: expired for block",
    "dfs.NameNode: secret=false",
    "delegation_token: expired",
])
def test_documented_limit_harmless_assignment_is_rejected(line):
    assert outcome(line) == "REJECTED"


@pytest.mark.parametrize("line", [r"copy from \\a\share", r"copy from \\7\share"])
def test_documented_limit_one_character_unc_server_is_accepted(line):
    assert outcome(line) == line
    assert "one-character server name" in EvidenceRedactor.__doc__


def test_documented_limit_host_without_a_dot_is_accepted():
    assert outcome("host datanode17 down") == "host datanode17 down"
    assert "host name without a dot" in EvidenceRedactor.__doc__


# --- known defects, not fixed: false positives -------------------------------

def known_defect(reason):
    return pytest.mark.xfail(strict=True, raises=AssertionError, reason=reason)


@pytest.mark.parametrize(("line", "kept"), [
    pytest.param(
        "using basic authentication for the web UI", "basic authentication",
        marks=known_defect("text follows the phrase, so it cannot be told from a value"), id="basic_prose_continued"),
    pytest.param(
        "bearer of this block", "bearer of",
        marks=known_defect("'bearer <word>' is taken for a token"), id="bearer_prose"),
    pytest.param(
        "open dfs.client.example.address now", "dfs.client.example.address",
        marks=known_defect("only some configuration key suffixes are protected"), id="other_config_suffix"),
])
def test_known_false_positive(line, kept):
    assert kept in outcome(line)


# --- known defects, not fixed: false negatives -------------------------------

@pytest.mark.parametrize("line", [
    pytest.param(f"open /{SECRET}", marks=known_defect("single path segment"), id="single_segment"),
    pytest.param(f"open /srv/My {SECRET}/part", marks=known_defect("space in a path"), id="space_in_path"),
])
def test_known_false_negative(line):
    assert SECRET not in outcome(line)


# --- user identity and paths: masked, consistently ---------------------------

# name: (line, expected). "alice" must have one alias in every form.
IDENTITY = {
    "ugi": ("ugi=alice ip=/10.0.0.1 cmd=open", "ugi=USER_001 ip=/IP_001 cmd=open"),
    "ugi_with_groups": ("ugi=alice,staff,supergroup cmd=open", "ugi=USER_001,USER_002,supergroup cmd=open"),
    "ugi_auth": ("ugi=alice (auth:SIMPLE)", "ugi=USER_001 (auth:SIMPLE)"),
    "ugi_proxy": ("ugi=alice (auth:PROXY) via bob (auth:SIMPLE)", "ugi=USER_001 (auth:PROXY) via USER_002 (auth:SIMPLE)"),
    "ugi_dotted_name": ("ugi=alice.smith cmd=open", "ugi=USER_001 cmd=open"),
    "perm": ("perm=alice:supergroup:rw-r--r--", "perm=USER_001:supergroup:rw-r--r--"),
    "perm_group": ("perm=alice:research:rwxr-x---", "perm=USER_001:USER_002:rwxr-x---"),
    "perm_null": ("src=null dst=null perm=null", "src=null dst=null perm=null"),
    "local_address": ("login alice@localhost.", "login USER_001@localhost."),
    "home_directory": ("open /home/alice/data", "open /home/USER_001/PATHSEG_001"),
    "non_ascii_user": ("open /user/\u015fahin/x", "open /user/USER_001/PATHSEG_001"),
    "non_ascii_segment": ("open /srv/data/\u015fube/part", "open /PATHSEG_001/PATHSEG_002/PATHSEG_003/PATHSEG_004"),
    "decomposed_segment": ("open /srv/data/S\u0327ube/part", "open /PATHSEG_001/PATHSEG_002/PATHSEG_003/PATHSEG_004"),
    "composed_segment": ("open /srv/data/\u015eube/part", "open /PATHSEG_001/PATHSEG_002/PATHSEG_003/PATHSEG_004"),
    "decomposed_user": ("open /user/S\u0327ube/x", "open /user/USER_001/PATHSEG_001"),
    "partition_segment": ("open /data/date=2024/part", "open /PATHSEG_001/PATHSEG_002/PATHSEG_003"),
    "owner_field": ("owner=alice cmd=open", "owner=USER_001 cmd=open"),
    "owner_field_in_text": ("setOwner failed, owner=alice.smith, retry", "setOwner failed, owner=USER_001, retry"),
    "owner_before_full_stop": ("the owner=alice. Next", "the owner=USER_001. Next"),
    "owner_null": ("owner=null", "owner=null"),
    "owner_null_before_full_stop": ("owner=null.", "owner=null."),
    "owner_supergroup": ("owner=supergroup", "owner=supergroup"),
    "owner_already_aliased": ("owner=USER_001", "owner=USER_001"),
    "json_ugi": ('{"ugi":"alice"}', '{"ugi":"USER_001"}'),
    "json_ugi_spaced": ('{"cmd": "open", "ugi" : "alice"}', '{"cmd": "open", "ugi" : "USER_001"}'),
    "json_ugi_groups": ('{"ugi":"alice,staff,supergroup"}', '{"ugi":"USER_001,USER_002,supergroup"}'),
    "json_ugi_escaped": (json.dumps(json.dumps({"ugi": "alice"})), json.dumps(json.dumps({"ugi": "USER_001"}))),
    "ssh_login": ("ssh alice@datanode17", "ssh USER_001@datanode17"),
    "ssh_login_with_options": ("run ssh -p 22 -i key alice@datanode17 uptime", "run ssh -p 22 -i key USER_001@datanode17 uptime"),
    "scp_both_ends": ("scp alice@dn1:file bob@dn2:file", "scp USER_001@dn1:file USER_002@dn2:file"),
    "sftp_login": ("sftp alice@datanode17", "sftp USER_001@datanode17"),
    "rsync_login": ("rsync -av alice@datanode17:src dst", "rsync -av USER_001@datanode17:src dst"),
    "ssh_url": ("ssh://alice@datanode17", "ssh://USER_001@datanode17"),
    "ssh_login_to_ip": ("ssh alice@10.0.0.1", "ssh USER_001@IP_001"),
}


@pytest.mark.parametrize(("line", "expected"), IDENTITY.values(), ids=IDENTITY)
def test_identity_is_masked_on_every_entry_point(line, expected):
    assert redact(line) == (expected,)
    assert _initialized().redact_additional_texts([line]) == (expected,)
    value, changed = _initialized().redact_additional_value({"nested": [(line,)]})
    assert value == {"nested": [(expected,)]}
    assert changed == int(line != expected)


def test_one_user_and_path_have_one_alias_in_every_form():
    redactor = EvidenceRedactor()
    [evidence] = redactor.redact_batch(
        {SOURCE_ID: [
            "ugi=alice cmd=open src=/srv/data/\u015fube",
            "perm=alice:supergroup:rw-r--r--",
            "/user/alice /home/alice alice@localhost",
            "again /srv/data/\u015fube",
        ]},
        source_order=(SOURCE_ID,),
    )
    assert evidence.lines == (
        "ugi=USER_001 cmd=open src=/PATHSEG_001/PATHSEG_002/PATHSEG_003",
        "perm=USER_001:supergroup:rw-r--r--",
        "/user/USER_001 /home/USER_001 USER_001@localhost",
        "again /PATHSEG_001/PATHSEG_002/PATHSEG_003",
    )
    assert redactor.redact_additional_texts(["ugi=alice ugi=bob"]) == ("ugi=USER_001 ugi=USER_002",)
    assert redactor.redact_additional_texts([evidence.lines[2]]) == (evidence.lines[2],)


IDENTITY_FORMS = (
    f"ugi={SECRET} cmd=open",
    f'{{"ugi":"{SECRET}"}}',
    json.dumps(json.dumps({"ugi": SECRET})),
    f"perm={SECRET}:supergroup:rw-r--r--",
    f"owner={SECRET}",
    f"ssh {SECRET}@datanode17",
    f"/home/{SECRET}/data",
)


def test_one_user_has_one_alias_in_every_written_form():
    redactor = EvidenceRedactor()
    lines = redactor.redact_batch({SOURCE_ID: list(IDENTITY_FORMS)}, source_order=(SOURCE_ID,))[0].lines
    assert SECRET not in "".join(lines)
    assert lines[0] == "ugi=USER_001 cmd=open"
    assert lines[1] == '{"ugi":"USER_001"}'
    assert lines[2] == json.dumps(json.dumps({"ugi": "USER_001"}))
    assert lines[3] == "perm=USER_001:supergroup:rw-r--r--"
    assert lines[4] == "owner=USER_001"
    assert lines[5] == "ssh USER_001@datanode17"
    assert lines[6].startswith("/home/USER_001/")
    # A second user does not take the first one's alias.
    assert redactor.redact_additional_texts(["owner=bob"]) == ("owner=USER_002",)


def test_model_answer_is_masked_with_the_alias_of_the_evidence():
    redactor = EvidenceRedactor()
    redactor.redact_batch({SOURCE_ID: [f"ugi={SECRET} cmd=open"]}, source_order=(SOURCE_ID,))
    answer = {
        "summary": f"The owner field says owner={SECRET}.",
        "possible_causes": [f'The audit record {{"ugi":"{SECRET}"}} shows it.', f"Someone ran ssh {SECRET}@datanode17"],
        "evidence": (f"owner={SECRET}", "no identity here"),
        "confidence": 0.5,
    }
    safe, changed = redactor.redact_additional_value(answer)
    assert SECRET not in json.dumps(safe)
    assert safe["summary"] == "The owner field says owner=USER_001."
    assert safe["possible_causes"] == [
        'The audit record {"ugi":"USER_001"} shows it.',
        "Someone ran ssh USER_001@datanode17",
    ]
    assert safe["evidence"] == ("owner=USER_001", "no identity here")
    assert safe["confidence"] == 0.5 and changed == 4
    assert redactor.redact_additional_texts([f"owner={SECRET}"]) == ("owner=USER_001",)


def test_identity_forms_do_not_reach_the_llm_prompt():
    prompts = []

    class Client:
        def generate_json_with_metadata(self, **request):
            prompts.append(request["user_prompt"])
            raise RuntimeError("stop before any response")

        generate_json = generate_json_with_metadata

    [evidence] = EvidenceRedactor().redact_batch(
        {SOURCE_ID: [HEADER + "dfs.DataNode: " + form for form in IDENTITY_FORMS]},
        source_order=(SOURCE_ID,),
    )
    with pytest.raises(Exception):
        HDFSLogAnalyzer(client=Client()).explain_redacted_block(
            evidence=evidence, prediction=1, anomaly_score=0.9,
        )
    assert prompts and SECRET not in prompts[0]
    assert "owner=USER_001" in prompts[0] and "ssh USER_001@datanode17" in prompts[0]


def test_decomposed_and_composed_spellings_are_masked_and_leave_no_tail():
    for name in ("S\u0327ube", "\u015eube", "Cagri\u0302x"):
        [masked] = redact(f"open /srv/data/{name}/part")
        assert masked == "open /PATHSEG_001/PATHSEG_002/PATHSEG_003/PATHSEG_004"
        assert not any(unicodedata.category(char) == "Mn" for char in masked)


@pytest.mark.parametrize("line", [
    "object DFSClient@1a2b3c4d closed",
    "flags rw-r--r-- and value perm=755",
    "plugin=alpha cmd=open",
    # Java object references are kept, also inside a connection command.
    "org.apache.hadoop.Foo@5f6e7d8c created",
    "ssh to DFSClient@1a2b3c4d failed",
    "ssh failed; DFSClient@1a2b3c4d closed",
    # "user@host" outside a connection command is not a login.
    "mail alice@datanode17 notify",
    "Thread@worker-3 started",
    "ssh connection to datanode17 refused",
    "co-owner=",
    "plugin_owner=alpha",
    "sshd restarted",
    '{"user":"alice","cmd":"open"}',
])
def test_look_alikes_are_left_alone(line):
    assert outcome(line) == line


# --- needless rejection and masking: fixed without loosening -----------------

@pytest.mark.parametrize(("line", "expected"), [
    ("dfs.block.access.token.enable=true", "dfs.block.access.token.enable=true"),
    ("set dfs.block.access.key.update.interval.", "set dfs.block.access.key.update.interval."),
    ("hadoop.tmp.dir is unset", "hadoop.tmp.dir is unset"),
    ("using basic authentication", "using basic authentication"),
    ("Basic authentication is disabled.", "Basic authentication is disabled."),
    ("Basic block report enabled", "Basic block report enabled"),
    ("PWD=/home/alice/work", "PWD=/home/USER_001/PATHSEG_001"),
    ("env OLDPWD=/tmp/job;", "env OLDPWD=/PATHSEG_001/PATHSEG_002;"),
])
def test_ordinary_phrase_is_accepted(line, expected):
    assert outcome(line) == expected


@pytest.mark.parametrize("line", [
    "host dfs.corp.example down",
    "host dfs.node.enable.example down",
    "host node.cluster.enabled.example down",
    "user@dfs.corp.dir",
])
def test_host_names_resembling_config_keys_are_not_kept(line):
    assert outcome(line) != line


@pytest.mark.parametrize("line", [
    "Authorization: Basic dXNlcjpw",
    "Authorization: Basic authentication",
    "authorization=Basic block",
    '{"Authorization": "Basic authentication"}',
    "Basic dXNlcjpw",
    "Basic authentication dXNlcjpw",
    "Basic authentication: dXNlcjpw",
    "Basic block report dXNlcjpw",
    "Bearer abc.def using basic authentication",
    "Basic dXNlcjpw then basic block report enabled",
    "password=x using basic authentication",
    "PWD=hunter2",
    "DB_PWD=/tmp/hunter2",
    "PWD=/aB3xYz9=",
    "pwd=/home/alice",
    "PWD=/home/alice:hunter2",
    "PWD=/tmp password=hunter2",
])
def test_exemptions_do_not_hide_a_credential(line):
    assert outcome(line) == "REJECTED"


@pytest.mark.parametrize(("guard", "line"), [
    ("_AUTH_PROSE", "using basic authentication"),
    ("_PWD_DIRECTORY", "PWD=/home/alice"),
])
def test_exemption_is_what_accepts(guard, line, monkeypatch):
    assert outcome(line) != "REJECTED"
    monkeypatch.setattr(privacy, guard, re.compile(r"(?!)"))
    assert outcome(line) == "REJECTED"
