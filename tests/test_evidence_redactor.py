from __future__ import annotations

import json
import pytest

from src.privacy import EvidenceRedactor, RedactedBlockEvidence


def test_redaction_is_ordered_consistent_injective_and_preserves_java_names():
    source = {
        "blk_alpha": [
            "081111 085914 27 INFO dfs.FSNamesystem: blk_alpha node 10.20.30.40 /user/alice/data/part-1.log",
            "java.lang.IllegalStateException: resolver.example is unavailable",
        ],
        "blk_beta": ["10.20.30.40 resolver.example and second.example"],
    }
    output = EvidenceRedactor().redact_batch(source, source_order=("blk_alpha", "blk_beta"))

    assert [row.public_block_id for row in output] == ["BLOCK_001", "BLOCK_002"]
    assert len(output[0].lines) == 2 and len(output[1].lines) == 1
    assert "BLOCK_001" in output[0].lines[0]
    assert "IP_001" in output[0].lines[0] and "IP_001" in output[1].lines[0]
    assert "/user/USER_001/PATHSEG_001/PATHSEG_002" in output[0].lines[0]
    assert "dfs.FSNamesystem" in output[0].lines[0]
    assert "java.lang.IllegalStateException" in output[0].lines[1]
    assert "IDENTIFIER_001" in output[0].lines[1]
    assert "IDENTIFIER_001" in output[1].lines[0]
    assert "IDENTIFIER_002" in output[1].lines[0]
    combined = "\n".join(line for item in output for line in item.lines)
    for raw in ("blk_alpha", "blk_beta", "10.20.30.40", "alice", "resolver.example", "second.example"):
        assert raw not in combined
    assert len({"IDENTIFIER_001", "IDENTIFIER_002"}) == 2
    assert not hasattr(output[0], "alias_map")


def test_same_input_and_order_produce_same_result_and_aliases_are_not_redacted_again():
    source = {"blk_gamma": ["event resolver.example"]}
    redactor = EvidenceRedactor()
    first = redactor.redact_batch(source, source_order=("blk_gamma",))
    second = redactor.redact_batch(source, source_order=("blk_gamma",))
    assert first == second
    again = redactor.redact_batch(
        {"blk_gamma": [first[0].lines[0]]}, source_order=("blk_gamma",)
    )
    assert "IDENTIFIER_001" in again[0].lines[0]


def test_source_order_must_match_batch_without_duplicates():
    redactor = EvidenceRedactor()
    invalid = (
        ({"blk_a": ["x"]}, ("blk_a", "blk_a")),
        ({"blk_a": ["x"], "blk_b": ["y"]}, ("blk_a",)),
    )
    for evidence, order in invalid:
        try:
            redactor.redact_batch(evidence, source_order=order)
        except ValueError:
            pass
        else:
            raise AssertionError("invalid batch ordering was accepted")


def test_public_constructor_is_rejected_and_redactor_issues_immutable_evidence():
    with pytest.raises(TypeError, match="EvidenceRedactor"):
        RedactedBlockEvidence("raw-block-id", ("raw log line",))

    item = EvidenceRedactor().redact_batch(
        {"blk_safe": ["first", "second"]}, source_order=("blk_safe",)
    )[0]
    assert item.public_block_id == "BLOCK_001"
    assert item.lines == ("first", "second")
    assert isinstance(item.lines, tuple)


def test_additional_generated_text_reuses_batch_alias_scope_and_redacts_new_block_ids():
    redactor = EvidenceRedactor()
    evidence = redactor.redact_batch(
        {
            "blk_1": ["INFO blk_1 copied to 10.20.30.40 at dn.example.net /user/alice/data"],
            "blk_2": ["WARN blk_2 references blk_77"],
        },
        source_order=("blk_1", "blk_2"),
    )
    generated = redactor.redact_additional_texts((
        "Model echoed blk_1 and blk_77, IP 10.20.30.40, host dn.example.net, /user/alice/data",
        "New block blk_99; Java type org.apache.hadoop.FSNamesystem",
    ))

    assert "BLOCK_001" in generated[0] and "BLOCK_003" in generated[0]
    assert "IP_001" in evidence[0].lines[0] and "IP_001" in generated[0]
    assert "IDENTIFIER_001" in evidence[0].lines[0] and "IDENTIFIER_001" in generated[0]
    assert "/user/USER_001/" in generated[0]
    assert "BLOCK_004" in generated[1]
    assert "org.apache.hadoop.FSNamesystem" in generated[1]
    for raw in ("blk_1", "blk_77", "blk_99", "10.20.30.40", "dn.example.net", "alice"):
        assert all(raw not in text for text in generated)


def test_evidence_and_generated_output_share_aliases_and_new_values_get_new_aliases():
    source_id = "blk_7654321"
    redactor = EvidenceRedactor()
    evidence = redactor.redact_batch(
        {source_id: ["contact 10.20.30.40 host.synthetic.example /user/synthetic/home"]},
        source_order=(source_id,),
    )[0]
    generated = redactor.redact_additional_texts((
        "blk_7654321 repeated 10.20.30.40 host.synthetic.example; "
        "new 10.20.30.41 new-host.synthetic.example /user/synthetic/home "
        "blk_7654322",
    ))[0]

    assert evidence.public_block_id == "BLOCK_001"
    assert "IP_001" in evidence.lines[0] and "IP_001" in generated
    assert "IDENTIFIER_001" in evidence.lines[0] and "IDENTIFIER_001" in generated
    assert "IP_002" in generated
    assert "IDENTIFIER_002" in generated
    assert "BLOCK_001" in generated and "BLOCK_002" in generated
    assert "/user/USER_001/PATHSEG_001" in evidence.lines[0]
    assert "/user/USER_001/PATHSEG_001" in generated
    for raw in (
        source_id, "10.20.30.40", "host.synthetic.example",
        "10.20.30.41", "new-host.synthetic.example", "blk_7654322",
    ):
        assert raw not in generated
    assert "alias" not in repr(evidence).lower()
    assert "10.20.30.40" not in repr(evidence)
    serialized = json.dumps({"id": evidence.public_block_id, "lines": evidence.lines})
    assert "10.20.30.40" not in serialized
    assert source_id not in serialized


def test_distinct_redaction_scopes_do_not_share_value_alias_maps():
    first = EvidenceRedactor()
    first.redact_batch(
        {"blk_first": ["connect 10.1.2.3 host.synthetic.example"]},
        source_order=("blk_first",),
    )
    second = EvidenceRedactor()
    second.redact_batch(
        {"blk_second": ["connect 10.1.2.3 host.synthetic.example"]},
        source_order=("blk_second",),
    )

    assert first._alias_maps is not second._alias_maps
    assert first._alias_maps["IP"] is not second._alias_maps["IP"]
    assert first._alias_maps["IDENTIFIER"] is not second._alias_maps["IDENTIFIER"]
    assert "10.1.2.3" in first._alias_maps["IP"]
    assert "host.synthetic.example" in first._alias_maps["IDENTIFIER"]


def test_existing_alias_numbers_are_reserved_from_new_raw_values():
    evidence = EvidenceRedactor().redact_batch(
        {"blk_alias": ["existing IP_001 plus new address 10.1.2.3"]},
        source_order=("blk_alias",),
    )[0]
    assert "IP_001" in evidence.lines[0]
    assert "10.1.2.3" not in evidence.lines[0]
    assert "IP_002" in evidence.lines[0]


def test_clear_releases_scope_mappings_and_disables_additional_redaction():
    redactor = EvidenceRedactor()
    redactor.redact_batch(
        {"blk_clear": ["contact 10.1.2.3"]}, source_order=("blk_clear",)
    )
    assert redactor._alias_maps is not None
    assert "10.1.2.3" in redactor._alias_maps["IP"]

    redactor.clear()

    assert redactor._alias_maps is None
    with pytest.raises(RuntimeError, match="redact_batch"):
        redactor.redact_additional_texts(("contact 10.1.2.3",))


def test_redacting_already_redacted_evidence_does_not_renumber_user_alias():
    redactor = EvidenceRedactor()
    evidence = redactor.redact_batch(
        {"blk_alias": ["INFO /user/person/data"]},
        source_order=("blk_alias",),
    )[0]
    safe = redactor.redact_additional_texts(evidence.lines)[0]
    assert safe == evidence.lines[0]


def test_additional_text_requires_an_initialized_batch_scope():
    with pytest.raises(RuntimeError, match="redact_batch"):
        EvidenceRedactor().redact_additional_texts(("sensitive text",))


@pytest.mark.parametrize("line", [
    "contact person@example.invalid",
    r"failed at C:\Users\private\service.log",
    "password=synthetic-secret",
    "Authorization: Bearer synthetic-token",
])
def test_uncovered_sensitive_patterns_fail_closed(line):
    with pytest.raises(ValueError, match="outside the configured redactor coverage"):
        EvidenceRedactor().redact_batch(
            {"blk_guard": [line]}, source_order=("blk_guard",)
        )

    redactor = EvidenceRedactor()
    redactor.redact_batch({"blk_guard": ["safe"]}, source_order=("blk_guard",))
    with pytest.raises(ValueError, match="outside the configured redactor coverage"):
        redactor.redact_additional_texts((line,))


# --- gaps found in the pre-merge audit --------------------------------------

@pytest.mark.parametrize(("line", "address"), [
    ("Connection reset by 10.251.43.21.", "10.251.43.21"),
    ("host_10.251.43.21 is down", "10.251.43.21"),
    ("peer 10.251.43.21_retry", "10.251.43.21"),
    ("Connection reset by fe80::1ff:fe23:4567.", "fe80::1ff:fe23:4567"),
])
def test_address_next_to_punctuation_or_underscore_is_redacted(line, address):
    [evidence] = EvidenceRedactor().redact_batch({"blk_1": [line]}, source_order=("blk_1",))
    assert address not in evidence.lines[0]
    assert "IP_001" in evidence.lines[0]


def test_longer_dotted_number_is_not_treated_as_an_address():
    [evidence] = EvidenceRedactor().redact_batch(
        {"blk_1": ["build 1.2.3.4.5 ready"]}, source_order=("blk_1",),
    )
    assert "1.2.3.4.5" in evidence.lines[0]


@pytest.mark.parametrize("line", [
    '{"password": "synthetic-value"}',
    "{'api_key': 'synthetic-value'}",
    "access_token=synthetic-value",
    "client_secret: synthetic-value",
    r"reading \\fileserver\share\synthetic\x",
    r'{"path": "\\\\fileserver\\share\\x"}',
])
def test_quoted_secrets_and_unc_paths_fail_closed(line):
    with pytest.raises(ValueError, match="outside the configured redactor coverage"):
        EvidenceRedactor().redact_batch({"blk_1": [line]}, source_order=("blk_1",))


@pytest.mark.parametrize("line", [
    "accessToken=synthetic",
    "authToken: synthetic",
    '{"clientSecret": "synthetic"}',
    r'{\"password\": \"synthetic\"}',
    "<password>synthetic</password>",
    "tool --password synthetic",
    "\\\\\u015fube\\share",
    r"path=\\10.0.0.1\share",
])
def test_camel_case_escaped_and_non_ascii_secrets_fail_closed(line):
    with pytest.raises(ValueError, match="outside the configured redactor coverage"):
        EvidenceRedactor().redact_batch({"blk_1": [line]}, source_order=("blk_1",))


@pytest.mark.parametrize("line", [
    r"pattern \\d+\\.\\d+ did not match",
    r"escaped newline \\n\\t done",
    r"a\\bb",
    "BlockTokenSecretManager: Updating block keys",
    "block token is disabled",
    "DelegationTokenSecretManager: token count 3",
    "tokenizer=standard",
    "usage: tool --password",
    "081109 203518 143 INFO dfs.DataNode$DataXceiver: Receiving block blk_-1 src: /10.0.0.1:54106",
])
def test_ordinary_log_text_is_not_rejected(line):
    [evidence] = EvidenceRedactor().redact_batch({"blk_1": [line]}, source_order=("blk_1",))
    assert evidence.lines
