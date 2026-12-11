
from src.orchestration.graph import build_graph


def main():
    graph = build_graph()

    scenarios = [
        {
            "name": "APPROBATION VALIDE",
            "quality_gate": "PASS",
            "human_approval": "APPROVED",
            "model_hash": "abc123",
            "approval_model_hash": "abc123",
        },
        {
            "name": "MODELE REJETE",
            "quality_gate": "PASS",
            "human_approval": "REJECTED",
            "model_hash": "abc123",
            "approval_model_hash": "abc123",
        },
        {
            "name": "APPROBATION EN ATTENTE",
            "quality_gate": "PASS",
            "human_approval": "PENDING",
            "model_hash": "abc123",
            "approval_model_hash": "",
        },
        {
            "name": "HASH DIFFERENT",
            "quality_gate": "PASS",
            "human_approval": "APPROVED",
            "model_hash": "abc123",
            "approval_model_hash": "xyz789",
        },
        {
            "name": "QUALITY GATE ECHOUE",
            "quality_gate": "FAIL",
            "human_approval": "APPROVED",
            "model_hash": "abc123",
            "approval_model_hash": "abc123",
        },
    ]

    for scenario in scenarios:
        print(f"\n===== {scenario['name']} =====")

        initial_state = {
            "run_id": "test-approval",
            "trace": [],
            **{
                key: value
                for key, value in scenario.items()
                if key != "name"
            },
        }

        result = graph.invoke(initial_state)

        for step in result["trace"]:
            print(" -", step)


if __name__ == "__main__":
    main()
