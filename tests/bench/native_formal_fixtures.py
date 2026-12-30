"""Synthetic in-memory identities only; no real benchmark release is created."""

import hashlib, json


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def make_candidate():
    nodes = [{"logical_node": f"{i:02}", "units": []} for i in range(1, 4)]
    samples = []
    trials = []
    cursor = 0
    for index in range(105):
        count = 3 if index < 93 else 2
        task = f"V{index % 9 + 1:02}"
        name = f"{task}-synthetic-{index:02}"
        members = [
            {"id": f"synthetic-{i:03}", "sha256": digest(["synthetic-sample", i]), "task_id": task}
            for i in range(cursor, cursor + count)
        ]
        planned = []
        for i, sample in enumerate(members, cursor):
            planned.append({"sample_sha256": sample["sha256"], "arm": "native", "repeat": 0})
            if i < 50:
                planned.append({"sample_sha256": sample["sha256"], "arm": "one_pass", "repeat": 0})
            if i < 35:
                planned.append({"sample_sha256": sample["sha256"], "arm": "native", "repeat": 1})
        identity = {
            "model_id": "synthetic-expert-" + task,
            "source_commit": "a" * 40,
            "weights_sha256": digest(["synthetic-weight", task]),
            "environment_sha256": digest("synthetic-env"),
            "protocol_acceptance_sha256": digest(["synthetic-acceptance", task]),
        }
        config = {
            "name": "synthetic-native-formal-" + name.lower(),
            "mode": "formal",
            "execution_enabled": False,
            "provider": {"model": "us.openai.gpt-6.3-astra"},
            "native_codex_workspace": True,
            "agent_system": "codex-cli",
            "harness": {
                "framework": "codex-cli",
                "agent": "exec-native-workspace",
                "version": "0.177.4",
                "builtin_shell": True,
                "builtin_view_image": True,
            },
            "codex_runtime": {
                "binary_env": "AVB_SYNTHETIC_TEST_BINARY",
                "binary_sha256": digest("synthetic-binary"),
                "host_sha256": digest("synthetic-host"),
                "model_alias": "gpt-6.3-astra",
            },
            "generation": {"reasoning_effort": "high", "temperature": None},
            "deadline_epoch": 2000000000,
            "arms": sorted({t["arm"] for t in planned}),
            "expert_plan": {task: {"E1": digest(identity)}},
            "evaluation_contract_sha256": digest(["synthetic-scorer", task]),
            "limits": {
                "api_concurrency": 1,
                "episode_usd_micros": 24000000,
                "campaign_usd_micros": 24000000 * len(planned),
                "max_requests_per_episode": 64,
            },
        }
        nodes[index % 3]["units"].append(
            {
                "id": name,
                "samples": members,
                "trial_identities": planned,
                "candidate_config": config,
                "original_expert_spec": {"identity": identity},
            }
        )
        samples.extend(members)
        trials.extend(planned)
        cursor += count
    return {
        "schema": "avb.synthetic-native-formal-test.v1",
        "execution_enabled": False,
        "formal_started": False,
        "expected_inputs": 303,
        "expected_agent_trials": 388,
        "expected_expert_tasks": 303,
        "nodes": nodes,
        "inputs": samples,
        "trials": trials,
        "model": "us.openai.gpt-6.3-astra",
        "original_coordinator_sha256": digest("synthetic-coordinator"),
        "prediction_semantics_base_sha256": digest("synthetic-prediction-base"),
        "api_cap_usd_micros": 9312000000,
    }
