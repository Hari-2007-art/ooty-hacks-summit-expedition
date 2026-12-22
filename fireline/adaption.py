
import os
import tempfile

from dotenv import load_dotenv
from fireline.data import make_training_examples

load_dotenv()

COLUMN_MAPPING = {
    "prompt": "prompt",
    "completion": "completion"
}


def adaption_status():
    if not os.getenv("ADAPTION_API_KEY"):
        return "Not connected: ADAPTION_API_KEY is not configured."

    try:
        from adaption import Adaption
        client = Adaption()
        client.close()
        return "Connected: Adaption SDK and API key are available."

    except Exception as e:
        return f"Adaption connection error: {e}"


def ask_adaption(question, grid, env, simulation=None):
    if not os.getenv("ADAPTION_API_KEY"):
        return "Adaption is not connected. Configure ADAPTION_API_KEY."

    client = None

    try:
        from adaption import Adaption

        client = Adaption()

        risk = float(
            grid["vegetation"].mean() * 0.24
            + (1 - grid["moisture"].mean()) * 0.20
            + (grid["slope"].mean() / 45) * 0.18
            + env["temperature"] / 48 * 0.16
            + env["wind_speed"] / 60 * 0.16
            + (1 - env["humidity"] / 100) * 0.06
        )

        metrics = "No simulation has been run yet."

        if simulation:
            metrics = (
                f"Burned cells: {simulation['burned_cells']}; "
                f"containment estimate: {simulation['containment_min']} minutes; "
                f"unit travel: {simulation['travel_cells']} grid cells."
            )

        response = client.responses.create(
            model="qwen3.5-397b",
            instructions=(
                "You are FIRELINE's wildfire simulation analyst. "
                "Explain model outputs cautiously. Never present a "
                "simulation as a real-world forecast or emergency instruction. "
                "Distinguish assumptions from observed data."
            ),
            input=(
                f"Question: {question}\n"
                f"Environmental conditions: {env}\n"
                f"Mean proxy risk: {risk:.3f}\n"
                f"{metrics}\n"
                "Provide a concise, evidence-aware operational explanation."
            )
        )

        return response.output_text

    except Exception as e:
        return f"Adaption request failed: {e}"

    finally:
        if client:
            client.close()


def prepare_adaption_data(grid, env, n=1200):
    """
    Generate and upload synthetic instruction examples.
    Estimate adaptation credits without starting a paid run.
    """

    if not os.getenv("ADAPTION_API_KEY"):
        return {
            "status": "not_connected",
            "message": "Configure ADAPTION_API_KEY first."
        }

    client = None
    path = None

    try:
        from adaption import Adaption

        training = make_training_examples(grid, env, n)

        with tempfile.NamedTemporaryFile(
            mode="w",
            suffix=".csv",
            delete=False,
            encoding="utf-8",
            newline=""
        ) as f:
            path = f.name
            training.to_csv(path, index=False)

        client = Adaption()

        dataset = client.datasets.upload_file(
            path,
            name="FIRELINE_Wildfire_Instruction_Data",
            processing_mode="adapt"
        )

        dataset_id = dataset.dataset_id

        estimate = client.datasets.adapt(
            dataset_id,
            column_mapping=COLUMN_MAPPING,
            estimate=True
        )

        return {
            "status": "estimated",
            "dataset_id": dataset_id,
            "rows_uploaded": len(training),
            "estimated_credits": estimate.estimated_credits_consumed,
            "estimated_minutes": estimate.estimated_minutes,
            "message": (
                "Dataset uploaded and adaptation cost estimated. "
                "No adaptation run has been started."
            )
        }

    except Exception as e:
        return {
            "status": "error",
            "message": str(e)
        }

    finally:
        if path and os.path.exists(path):
            os.unlink(path)

        if client:
            client.close()


def start_adaption_run(dataset_id):
    """
    Start the actual adaptation run for an already estimated dataset.
    This operation may consume credits.
    """

    if not os.getenv("ADAPTION_API_KEY"):
        return {
            "status": "not_connected",
            "message": "Adaption API key is not configured."
        }

    client = None

    try:
        from adaption import Adaption

        client = Adaption()

        run = client.datasets.adapt(
            dataset_id,
            column_mapping=COLUMN_MAPPING,
            estimate=False
        )

        return {
            "status": "submitted",
            "dataset_id": run.dataset_id or dataset_id,
            "run_id": run.run_id,
            "estimated_credits": run.estimated_credits_consumed,
            "estimated_minutes": run.estimated_minutes,
            "message": "Adaptation run submitted."
        }

    except Exception as e:
        return {
            "status": "error",
            "message": str(e)
        }

    finally:
        if client:
            client.close()


def check_adaption_status(dataset_id):
    if not os.getenv("ADAPTION_API_KEY"):
        return {"status": "not_connected"}

    client = None

    try:
        from adaption import Adaption

        client = Adaption()
        result = client.datasets.get_status(dataset_id)

        return result.model_dump()

    except Exception as e:
        return {
            "status": "error",
            "message": str(e)
        }

    finally:
        if client:
            client.close()


def get_adaption_evaluation(dataset_id):
    if not os.getenv("ADAPTION_API_KEY"):
        return {"status": "not_connected"}

    client = None

    try:
        from adaption import Adaption

        client = Adaption()
        result = client.datasets.get_evaluation(dataset_id)

        return result.model_dump()

    except Exception as e:
        return {
            "status": "error",
            "message": str(e)
        }

    finally:
        if client:
            client.close()


# Compatibility function for the existing dashboard.
# It now estimates only; it does not start a paid adaptation run.
def run_adaptive_data(grid, env):
    return prepare_adaption_data(grid, env)
