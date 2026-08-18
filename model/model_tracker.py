import copy
import datetime
import json
import threading
from pathlib import Path
from typing import Dict, Optional, Set

import bittensor as bt
from model.data import ModelMetadata


class ModelTracker:
    """Tracks the current model for each miner.

    Thread safe.
    """

    def __init__(
        self,
    ):
        # Create a dict from miner hotkey to model metadata.
        self.miner_hotkey_to_model_metadata_dict = dict()
        # Create a dict from miner hotkey to last time it was evaluated/loaded/updated
        self.miner_hotkey_to_last_touched_dict = dict()

        # Make this class thread safe because it will be accessed by multiple threads.
        # One for the downloading new models loop and one for the validating models loop.
        self.lock = threading.RLock()

    def save_state(self, filepath):
        """Save the current model metadata state as validated JSON.

        The state file is written through a temporary file and atomically replaced so
        readers never observe a partially written document.
        """

        path = Path(filepath)
        temporary_path = path.with_name(f".{path.name}.tmp")
        with self.lock:
            state = {
                hotkey: metadata.dict()
                for hotkey, metadata in self.miner_hotkey_to_model_metadata_dict.items()
            }
            with temporary_path.open("w", encoding="utf-8") as state_file:
                json.dump(state, state_file, indent=2, sort_keys=True)
                state_file.write("\n")
            temporary_path.replace(path)

    def load_state(self, filepath):
        """Load and validate model metadata state from a JSON file.

        JSON is used instead of pickle because the state file may be replaced by an
        attacker with filesystem access, while pickle deserialization can execute
        arbitrary code. The in-memory state is changed only after the complete file
        has been parsed and validated.
        """

        path = Path(filepath)
        try:
            with path.open("r", encoding="utf-8") as state_file:
                raw_state = json.load(state_file)
        except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise ValueError(f"Unable to load tracker state from {path}: {exc}") from exc

        if not isinstance(raw_state, dict):
            raise ValueError(f"Tracker state in {path} must be a JSON object")

        parsed_state: Dict[str, ModelMetadata] = {}
        for hotkey, raw_metadata in raw_state.items():
            if not isinstance(hotkey, str):
                raise ValueError(f"Tracker state in {path} contains a non-string miner hotkey")
            try:
                parsed_state[hotkey] = ModelMetadata.parse_obj(raw_metadata)
            except (TypeError, ValueError) as exc:
                raise ValueError(
                    f"Tracker state in {path} contains invalid metadata for miner {hotkey!r}: {exc}"
                ) from exc

        with self.lock:
            self.miner_hotkey_to_model_metadata_dict = parsed_state

    def get_miner_hotkey_to_model_metadata_dict(self) -> Dict[str, ModelMetadata]:
        """Returns the mapping from miner hotkey to model metadata."""

        # Return a copy to ensure outside code can't modify the scores.
        with self.lock:
            return copy.deepcopy(self.miner_hotkey_to_model_metadata_dict)

    def get_model_metadata_for_miner_hotkey(
        self, hotkey: str
    ) -> Optional[ModelMetadata]:
        """Returns the model metadata for a given hotkey if any."""

        with self.lock:
            if hotkey in self.miner_hotkey_to_model_metadata_dict:
                return self.miner_hotkey_to_model_metadata_dict[hotkey]
            return None

    def get_miner_hotkey_to_last_touched_dict(self) -> Dict[str, datetime.datetime]:
        """Returns the mapping from miner hotkey to last time it was touched."""

        # Return a copy to ensure outside code can't modify the scores.
        with self.lock:
            return copy.deepcopy(self.miner_hotkey_to_last_touched_dict)

    def on_hotkeys_updated(self, incoming_hotkeys: Set[str]):
        """Notifies the tracker which hotkeys are currently being tracked on the metagraph."""

        with self.lock:
            existing_hotkeys = set(self.miner_hotkey_to_model_metadata_dict.keys())
            for hotkey in existing_hotkeys - incoming_hotkeys:
                del self.miner_hotkey_to_model_metadata_dict[hotkey]
                bt.logging.trace(f"Removed outdated hotkey metadata: {hotkey} from ModelTracker")

            existing_hotkeys = set(self.miner_hotkey_to_last_touched_dict.keys())
            for hotkey in existing_hotkeys - incoming_hotkeys:
                del self.miner_hotkey_to_last_touched_dict[hotkey]
                bt.logging.trace(f"Removed outdated hotkey timestamp: {hotkey} from ModelTracker")

    def on_miner_model_updated(
        self,
        hotkey: str,
        model_metadata: ModelMetadata,
    ) -> None:
        """Notifies the tracker that a miner has had their associated model updated.

        Args:
            hotkey (str): The miner's hotkey.
            model_metadata (ModelMetadata): The latest model metadata of the miner.
        """
        with self.lock:
            self.miner_hotkey_to_model_metadata_dict[hotkey] = model_metadata
            self.miner_hotkey_to_last_touched_dict[hotkey] = datetime.datetime.now()

            bt.logging.trace(f"Updated Miner {hotkey}. ModelMetadata={model_metadata}.")

    def touch_miner_model(self, hotkey: str) -> None:
        """Notifies the tracker that a miner has been touched."""

        now = datetime.datetime.now()
        with self.lock:
            self.miner_hotkey_to_last_touched_dict[hotkey] = now

            bt.logging.trace(f"Touched Miner {hotkey}. datetime={now}.")

    def touch_all_miner_models(self) -> None:
        """Touch all miner models."""

        now = datetime.datetime.now()
        with self.lock:
            for hotkey in list(self.miner_hotkey_to_model_metadata_dict.keys()):
                self.miner_hotkey_to_last_touched_dict[hotkey] = now

            bt.logging.trace(f"Touched All Miners. datetime={now}.")
