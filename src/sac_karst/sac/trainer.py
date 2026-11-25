from __future__ import annotations

from dataclasses import dataclass, replace
from pathlib import Path
import json
import random
from typing import Any

import numpy as np
import pandas as pd
import torch

from sac_karst.sac.agent import SACAgent
from sac_karst.sac.config import SACEnvironmentConfig, SACTrainingConfig, normalize_archived_settings
from sac_karst.sac.environment import SACEnvironment
from sac_karst.sac.metrics import (
    discharge_metrics,
    discharge_metrics_table,
    kling_gupta_efficiency,
    restored_actual_history,
    restored_actual_metrics_table,
    scale_annual_discharge_amplitude,
)
from sac_karst.sac.normalization import FeatureNormalizer
from sac_karst.sac.parameterization import SACParameterization
from sac_karst.sac.particle_assimilation import run_particle_filter
from sac_karst.sac.particle_filter import fit_linear_autoregressive_forecaster
from sac_karst.sac.replay_buffer import ReplayBuffer


@dataclass
class SACTrainingResult:
    training_log: pd.DataFrame
    train_history: pd.DataFrame
    validation_history: pd.DataFrame
    test_history: pd.DataFrame
    best_train_history: pd.DataFrame
    best_validation_history: pd.DataFrame
    best_test_history: pd.DataFrame
    selected_deterministic_train_history: pd.DataFrame
    selected_deterministic_validation_history: pd.DataFrame
    selected_deterministic_test_history: pd.DataFrame
    best_validation_rmse: float
    best_validation_mae: float
    best_validation_kge: float
    best_validation_nse: float
    best_validation_episode: int


@dataclass
class _TrainingState:
    logs: list[dict[str, float | int]]
    last_train_history: pd.DataFrame
    last_validation_history: pd.DataFrame
    last_test_history: pd.DataFrame
    best_train_history: pd.DataFrame
    best_validation_history: pd.DataFrame
    best_test_history: pd.DataFrame
    selected_deterministic_train_history: pd.DataFrame
    selected_deterministic_validation_history: pd.DataFrame
    selected_deterministic_test_history: pd.DataFrame

    @classmethod
    def empty(cls) -> "_TrainingState":
        return cls(
            logs=[],
            last_train_history=pd.DataFrame(),
            last_validation_history=pd.DataFrame(),
            last_test_history=pd.DataFrame(),
            best_train_history=pd.DataFrame(),
            best_validation_history=pd.DataFrame(),
            best_test_history=pd.DataFrame(),
            selected_deterministic_train_history=pd.DataFrame(),
            selected_deterministic_validation_history=pd.DataFrame(),
            selected_deterministic_test_history=pd.DataFrame(),
        )

    @classmethod
    def from_checkpoint(cls, checkpoint: dict) -> "_TrainingState":
        return cls(
            logs=list(checkpoint["logs"]),
            last_train_history=checkpoint["last_train_history"],
            last_validation_history=checkpoint.get("last_validation_history", pd.DataFrame()),
            last_test_history=checkpoint.get("last_test_history", pd.DataFrame()),
            best_train_history=checkpoint["best_train_history"],
            best_validation_history=checkpoint.get("best_validation_history", pd.DataFrame()),
            best_test_history=checkpoint.get("best_test_history", pd.DataFrame()),
            selected_deterministic_train_history=checkpoint.get(
                "selected_deterministic_train_history",
                pd.DataFrame(),
            ),
            selected_deterministic_validation_history=checkpoint.get(
                "selected_deterministic_validation_history",
                pd.DataFrame(),
            ),
            selected_deterministic_test_history=checkpoint.get(
                "selected_deterministic_test_history",
                pd.DataFrame(),
            ),
        )

    def training_log_frame(self) -> pd.DataFrame:
        return pd.DataFrame(self.logs)


@dataclass
class _EpisodeTransition:
    date: pd.Timestamp
    observation: np.ndarray
    action: np.ndarray
    local_reward: float
    next_observation: np.ndarray
    done: bool
    qsim_m3s: float
    qtarget_m3s: float
    record_index: int


@dataclass
class _EarlyStoppingState:
    best_score: float = np.nan
    evaluations_since_improvement: int = 0


class SACTrainer:
    """Small, explicit SAC training loop for a regional tank environment."""

    def __init__(
        self,
        data_dir: str | Path,
        config: SACTrainingConfig | None = None,
        *,
        parameterization: SACParameterization | None = None,
        normalizer: FeatureNormalizer | None = None,
    ) -> None:
        self.data_dir = Path(data_dir)
        self.config = config or SACTrainingConfig()
        if self.config.agent.n_step_return_horizon <= 0:
            raise ValueError("agent.n_step_return_horizon must be positive.")
        if (
            self.config.agent.n_step_return_horizon > 1
            and self.config.environment.trajectory_reward.enabled
        ):
            raise ValueError(
                "agent.n_step_return_horizon > 1 cannot be combined with "
                "environment.trajectory_reward.enabled."
            )
        self.validation_selection_metric = _normalize_validation_metric(self.config.validation_selection_metric)
        self._excluded_replay_years = set(int(year) for year in self.config.data.excluded_replay_years)
        self.rng = np.random.default_rng(self.config.loop.seed)
        torch.manual_seed(self.config.loop.seed)
        torch.set_num_threads(1)
        self.train_env = SACEnvironment.from_project(
            self.data_dir,
            config=self._environment_config(
                "train",
                self.config.data.train_start,
                self.config.data.train_end,
            ),
            structure=self.config.model,
            discharge_target=self.config.discharge_target,
            spatial_groups=self.config.data.spatial_groups,
            parameterization_config=self.config.parameterization,
            parameterization=parameterization,
            normalizer=normalizer,
            normalize_observation=True,
        )
        self.validation_env = SACEnvironment.from_project(
            self.data_dir,
            config=self._environment_config(
                "validation",
                self.config.data.val_start,
                self.config.data.val_end,
            ),
            structure=self.config.model,
            discharge_target=self.config.discharge_target,
            spatial_groups=self.config.data.spatial_groups,
            parameterization=self.train_env.parameterization,
            normalizer=self.train_env.normalizer,
            reward_error_scale_reference_std=self.train_env.q_std,
        )
        self.test_env = SACEnvironment.from_project(
            self.data_dir,
            config=self._environment_config(
                "test",
                self.config.data.test_start,
                self.config.data.test_end,
            ),
            structure=self.config.model,
            discharge_target=self.config.discharge_target,
            spatial_groups=self.config.data.spatial_groups,
            parameterization=self.train_env.parameterization,
            normalizer=self.train_env.normalizer,
            reward_error_scale_reference_std=self.train_env.q_std,
        )
        self._scaled_validation_target: pd.Series | None = None
        self.validation_amplitude_scale: float | None = None
        if self.config.selection.scale_validation_amplitude:
            train_observed = self.train_env.dataset.q_actual_m3s.loc[
                self.config.data.train_start : self.config.data.train_end
            ]
            validation_observed = self.validation_env.dataset.q_actual_m3s.iloc[
                self.validation_env.active_indices
            ]
            self._scaled_validation_target, self.validation_amplitude_scale = (
                scale_annual_discharge_amplitude(train_observed, validation_observed)
            )
        observation_dims = {
            self.train_env.observation_dim,
            self.validation_env.observation_dim,
            self.test_env.observation_dim,
        }
        if len(observation_dims) != 1:
            raise ValueError(
                "Train, validation, and test environments must use the same observation dimension."
            )
        self.agent = SACAgent(
            obs_dim=self.train_env.observation_dim,
            action_dim=self.train_env.action_dim,
            config=replace(
                self.config.agent,
                n_regions=self.train_env.dataset.n_subregions,
                area_weights=tuple(float(value) for value in self.train_env.dataset.area_fractions),
                discharge_history_dim=len(self.train_env.config.discharge_history_lags),
                precipitation_history_dim=len(self.config.environment.precipitation_history_lags),
            ),
            structure=self.config.model,
        )
        self.buffer = ReplayBuffer(
            capacity=self.config.loop.replay_size,
            obs_dim=self.train_env.observation_dim,
            action_dim=self.train_env.action_dim,
            seed=self.config.loop.seed,
        )
        self.best_validation_rmse = np.nan
        self.best_validation_mae = np.nan
        self.best_validation_kge = np.nan
        self.best_validation_nse = np.nan
        self.best_validation_score = _initial_best_score(self.validation_selection_metric)
        self.highest_validation_selection_score = -np.inf
        self.best_validation_episode = 0

    def train(
        self,
        output_dir: str | Path | None = None,
        *,
        resume_checkpoint: str | Path | None = None,
        evaluate_test_during_training: bool = True,
    ) -> SACTrainingResult:
        start_episode, state = self._initial_training_state(resume_checkpoint)
        early_stopping_state = self._initial_early_stopping_state(state.logs)

        for episode in range(start_episode, self.config.loop.episodes + 1):
            train_history, loss_summary = self._run_training_episode()
            train_metrics = discharge_metrics(train_history)
            should_evaluate = self._should_evaluate_episode(episode)
            validation_history, validation_metrics = self._evaluate_validation_for_episode(should_evaluate)
            evaluate_test = bool(evaluate_test_during_training)
            test_history, test_metrics = self._evaluate_test_for_episode(
                should_evaluate,
                enabled=evaluate_test,
            )
            selection_metrics = self._selection_metrics(
                validation_metrics,
                validation_history,
            )
            is_best_validation = self._maybe_update_best_validation(
                state=state,
                episode=episode,
                should_evaluate=should_evaluate,
                train_history=train_history,
                validation_history=validation_history,
                validation_metrics=validation_metrics,
                test_history=test_history,
                evaluate_test=evaluate_test,
                selection_metrics=selection_metrics,
            )
            early_stopping_triggered = self._update_early_stopping_state(
                early_stopping_state,
                episode=episode,
                should_evaluate=should_evaluate,
                validation_metrics=selection_metrics,
            )
            log_row = self._build_log_row(
                episode=episode,
                train_history=train_history,
                train_metrics=train_metrics,
                validation_history=validation_history,
                validation_metrics=validation_metrics,
                test_metrics=test_metrics,
                selection_metrics=selection_metrics,
                is_best_validation=is_best_validation,
                early_stopping_state=early_stopping_state,
                early_stopping_triggered=early_stopping_triggered,
                loss_summary=loss_summary,
            )
            state.logs.append(log_row)
            self._write_best_snapshot(
                output_dir=output_dir,
                state=state,
                episode=episode,
                should_evaluate=should_evaluate,
                is_best_validation=is_best_validation,
                train_history=train_history,
                validation_history=validation_history,
                selection_metrics=selection_metrics,
                evaluate_test=evaluate_test,
            )
            if self.config.loop.verbose:
                print(
                    _format_progress(
                        log_row,
                        self.config.loop.episodes,
                        self._selection_metric_label(),
                        self._selection_reference_score(),
                    ),
                    flush=True,
                )
                if early_stopping_triggered:
                    print(
                        f"Early stopping at episode {episode}: validation "
                        f"{self._selection_metric_label().upper()} has not improved by "
                        f"{self.config.loop.early_stopping_min_delta:g} for "
                        f"{early_stopping_state.evaluations_since_improvement} evaluation(s).",
                        flush=True,
                    )
            self._update_last_histories(
                state=state,
                episode=episode,
                should_evaluate=should_evaluate,
                is_terminal_episode=episode == self.config.loop.episodes or early_stopping_triggered,
                train_history=train_history,
                validation_history=validation_history,
                test_history=test_history,
                evaluate_test=evaluate_test,
            )
            self._save_checkpoint_for_episode(
                output_dir,
                episode=episode,
                state=state,
                force=early_stopping_triggered,
            )
            if early_stopping_triggered:
                break

        training_log = state.training_log_frame()
        if output_dir is not None:
            self.write_outputs(
                output_dir=output_dir,
                training_log=training_log,
                train_history=state.last_train_history,
                validation_history=state.last_validation_history,
                test_history=state.last_test_history,
                best_train_history=state.best_train_history,
                best_validation_history=state.best_validation_history,
                best_test_history=state.best_test_history,
                selected_deterministic_train_history=state.selected_deterministic_train_history,
                selected_deterministic_validation_history=state.selected_deterministic_validation_history,
                selected_deterministic_test_history=state.selected_deterministic_test_history,
            )

        return SACTrainingResult(
            training_log=training_log,
            train_history=state.last_train_history,
            validation_history=state.last_validation_history,
            test_history=state.last_test_history,
            best_train_history=state.best_train_history,
            best_validation_history=state.best_validation_history,
            best_test_history=state.best_test_history,
            selected_deterministic_train_history=state.selected_deterministic_train_history,
            selected_deterministic_validation_history=state.selected_deterministic_validation_history,
            selected_deterministic_test_history=state.selected_deterministic_test_history,
            best_validation_rmse=float(self.best_validation_rmse),
            best_validation_mae=float(self.best_validation_mae),
            best_validation_kge=float(self.best_validation_kge),
            best_validation_nse=float(self.best_validation_nse),
            best_validation_episode=int(self.best_validation_episode),
        )

    def _initial_training_state(self, resume_checkpoint: str | Path | None) -> tuple[int, _TrainingState]:
        if resume_checkpoint is None:
            return 1, _TrainingState.empty()

        checkpoint = self.load_training_checkpoint(resume_checkpoint)
        completed_episode = int(checkpoint["episode"])
        if self.config.loop.episodes < completed_episode:
            raise ValueError(
                "Configured episode count is smaller than the checkpoint episode. "
                f"checkpoint={completed_episode}, configured={self.config.loop.episodes}"
            )
        return completed_episode + 1, _TrainingState.from_checkpoint(checkpoint)

    def _should_evaluate_episode(self, episode: int) -> bool:
        return episode % self.config.loop.eval_interval == 0 or episode == self.config.loop.episodes

    def _evaluate_validation_for_episode(self, should_evaluate: bool) -> tuple[pd.DataFrame, dict[str, float]]:
        if not should_evaluate:
            return pd.DataFrame(), _empty_metrics()
        validation_history = self.evaluate_validation()
        return validation_history, discharge_metrics(validation_history)

    def _evaluate_test_for_episode(
        self,
        should_evaluate: bool,
        *,
        enabled: bool,
    ) -> tuple[pd.DataFrame, dict[str, float]]:
        if not should_evaluate or not enabled:
            return pd.DataFrame(), _empty_metrics()
        test_history = self.evaluate_test()
        return test_history, discharge_metrics(test_history)

    def _selection_metrics(
        self,
        validation_metrics: dict[str, float],
        validation_history: pd.DataFrame,
    ) -> dict[str, float]:
        if self._scaled_validation_target is not None and not validation_history.empty:
            target = self._scaled_validation_target.reindex(
                pd.DatetimeIndex(validation_history["date"])
            )
            if target.isna().any():
                raise ValueError("Validation rollout dates do not match the scaled discharge target.")
            return discharge_metrics(validation_history.assign(Qobs_m3s=target.to_numpy()))
        return validation_metrics

    def _selection_metric_label(self) -> str:
        if self.config.selection.scale_validation_amplitude:
            return "scaled_nse"
        return self.validation_selection_metric

    def _initial_early_stopping_state(self, logs: list[dict[str, float | int]]) -> _EarlyStoppingState:
        state = _EarlyStoppingState()
        if not self._early_stopping_enabled():
            return state
        for row in logs:
            value = _metric_from_log_row(row, self._selection_metric_label())
            if np.isfinite(value):
                self._advance_early_stopping_state(state, value)
        return state

    def _update_early_stopping_state(
        self,
        state: _EarlyStoppingState,
        *,
        episode: int,
        should_evaluate: bool,
        validation_metrics: dict[str, float],
    ) -> bool:
        if (
            not should_evaluate
            or not self._early_stopping_enabled()
        ):
            return False

        self._advance_early_stopping_state(
            state,
            _selection_metric_value(validation_metrics, self.validation_selection_metric),
        )
        return (
            episode >= int(self.config.loop.early_stopping_min_episodes)
            and state.evaluations_since_improvement >= int(self.config.loop.early_stopping_patience)
        )

    def _advance_early_stopping_state(self, state: _EarlyStoppingState, candidate_score: float) -> None:
        if _selection_metric_improved_by_delta(
            candidate_score,
            state.best_score,
            self.validation_selection_metric,
            min_delta=float(self.config.loop.early_stopping_min_delta),
        ):
            state.best_score = float(candidate_score)
            state.evaluations_since_improvement = 0
        else:
            state.evaluations_since_improvement += 1

    def _early_stopping_enabled(self) -> bool:
        return int(self.config.loop.early_stopping_patience) > 0

    def _maybe_update_best_validation(
        self,
        *,
        state: _TrainingState,
        episode: int,
        should_evaluate: bool,
        train_history: pd.DataFrame,
        validation_history: pd.DataFrame,
        validation_metrics: dict[str, float],
        test_history: pd.DataFrame,
        evaluate_test: bool,
        selection_metrics: dict[str, float],
    ) -> bool:
        selection_eligible = bool(
            should_evaluate
            and episode >= int(self.config.loop.validation_selection_min_episode)
        )
        candidate_score = _selection_metric_value(selection_metrics, self.validation_selection_metric)
        if selection_eligible and self.validation_selection_metric in {"kge", "nse"}:
            self.highest_validation_selection_score = max(
                self.highest_validation_selection_score,
                candidate_score,
            )
        if self.validation_selection_metric in {"kge", "nse"}:
            is_best_validation = bool(
                selection_eligible
                and _score_rmse_candidate_preferred(
                    candidate_score=candidate_score,
                    candidate_rmse=selection_metrics["rmse"],
                    highest_score=self.highest_validation_selection_score,
                    selected_score=self.best_validation_score,
                    selected_rmse=self.best_validation_rmse,
                    has_selected=self.best_validation_episode > 0,
                    tolerance=float(self.config.loop.validation_selection_tolerance),
                )
            )
        else:
            is_best_validation = bool(
                selection_eligible
                and (
                    self.best_validation_episode == 0
                    or _selection_metric_improved(
                        candidate_score,
                        self.best_validation_score,
                        self.validation_selection_metric,
                    )
                )
            )
        if not is_best_validation:
            return False

        self.best_validation_rmse = selection_metrics["rmse"]
        self.best_validation_mae = selection_metrics["mae"]
        self.best_validation_kge = selection_metrics["kge"]
        self.best_validation_nse = selection_metrics["nse"]
        self.best_validation_score = candidate_score
        self.best_validation_episode = episode
        state.best_train_history = train_history
        state.best_validation_history = validation_history
        (
            state.selected_deterministic_train_history,
            state.selected_deterministic_validation_history,
            state.selected_deterministic_test_history,
        ) = self.evaluate_train_validation_test_deterministic(include_test=False)
        if evaluate_test and self.config.evaluation.mode == "deterministic":
            state.selected_deterministic_test_history = test_history.copy()
        state.best_test_history = test_history.copy() if evaluate_test else pd.DataFrame()
        return True

    def _build_log_row(
        self,
        *,
        episode: int,
        train_history: pd.DataFrame,
        train_metrics: dict[str, float],
        validation_history: pd.DataFrame,
        validation_metrics: dict[str, float],
        test_metrics: dict[str, float],
        selection_metrics: dict[str, float],
        is_best_validation: bool,
        early_stopping_state: _EarlyStoppingState,
        early_stopping_triggered: bool,
        loss_summary: dict[str, float | int],
    ) -> dict[str, float | int]:
        return {
            "episode": episode,
            "buffer_size": len(self.buffer),
            "train_reward_sum": _reward_sum(train_history),
            "train_trajectory_kge_mean": _finite_column_mean(
                train_history,
                "trajectory_kge",
            ),
            "train_trajectory_reward_sum": _column_sum(
                train_history,
                "reward_trajectory",
            ),
            "train_rmse": train_metrics["rmse"],
            "train_mae": train_metrics["mae"],
            "train_nse": train_metrics["nse"],
            "train_kge": train_metrics["kge"],
            "val_reward_sum": _reward_sum(validation_history),
            "val_rmse": validation_metrics["rmse"],
            "val_mae": validation_metrics["mae"],
            "val_nse": validation_metrics["nse"],
            "val_kge": validation_metrics["kge"],
            **(
                {
                    "val_scaled_nse": selection_metrics["nse"],
                    "val_scaled_rmse": selection_metrics["rmse"],
                    "validation_amplitude_scale": self.validation_amplitude_scale,
                }
                if self.validation_amplitude_scale is not None
                else {}
            ),
            "test_rmse": test_metrics["rmse"],
            "test_mae": test_metrics["mae"],
            "test_nse": test_metrics["nse"],
            "test_kge": test_metrics["kge"],
            "is_best_validation": int(is_best_validation),
            "best_validation_rmse_so_far": float(self.best_validation_rmse),
            "best_validation_kge_so_far": float(self.best_validation_kge),
            "highest_validation_selection_score_so_far": float(
                self.highest_validation_selection_score
            ),
            "best_validation_nse_so_far": float(self.best_validation_nse),
            "best_validation_nse_at_selected_model_so_far": float(self.best_validation_nse),
            "best_validation_selection_score_so_far": float(self.best_validation_score),
            "best_validation_episode_so_far": int(self.best_validation_episode),
            "early_stopping_wait": int(early_stopping_state.evaluations_since_improvement),
            "early_stopping_patience": int(self.config.loop.early_stopping_patience),
            "early_stopping_best_score": float(early_stopping_state.best_score),
            "early_stopping_best_kge": (
                float(early_stopping_state.best_score)
                if self.validation_selection_metric == "kge"
                else np.nan
            ),
            "early_stopping_triggered": int(early_stopping_triggered),
            "random_action_steps": int(self.config.loop.random_action_steps),
            "learning_starts": int(self.config.loop.learning_starts),
            **loss_summary,
        }

    def _write_best_snapshot(
        self,
        *,
        output_dir: str | Path | None,
        state: _TrainingState,
        episode: int,
        should_evaluate: bool,
        is_best_validation: bool,
        train_history: pd.DataFrame,
        validation_history: pd.DataFrame,
        selection_metrics: dict[str, float],
        evaluate_test: bool,
    ) -> None:
        if output_dir is None or not should_evaluate:
            return

        candidate_score = _selection_metric_value(selection_metrics, self.validation_selection_metric)
        best_snapshot_output_dir = self._best_snapshot_output_dir(
            output_dir,
            episode=episode,
            candidate_score=candidate_score,
            is_best_validation=is_best_validation,
        )
        if not is_best_validation and best_snapshot_output_dir is None:
            return

        training_log_so_far = state.training_log_frame()
        snapshot_reason = "best" if is_best_validation else "near_best"
        if is_best_validation:
            snapshot_train_history = state.best_train_history
            snapshot_validation_history = state.best_validation_history
            snapshot_test_history = state.best_test_history
            snapshot_selected_train = state.selected_deterministic_train_history
            snapshot_selected_validation = state.selected_deterministic_validation_history
            snapshot_selected_test = state.selected_deterministic_test_history
            self.write_best_outputs(
                output_dir=output_dir,
                training_log=training_log_so_far,
                best_train_history=snapshot_train_history,
                best_validation_history=snapshot_validation_history,
                best_test_history=snapshot_test_history,
                selected_deterministic_train_history=snapshot_selected_train,
                selected_deterministic_validation_history=snapshot_selected_validation,
                selected_deterministic_test_history=snapshot_selected_test,
            )
            models_dir = Path(output_dir) / "models"
            self.save_training_checkpoint(
                models_dir / "selected_checkpoint.pt",
                episode=episode,
                logs=state.logs,
                last_train_history=snapshot_train_history,
                last_validation_history=snapshot_validation_history,
                last_test_history=snapshot_test_history,
                best_train_history=snapshot_train_history,
                best_validation_history=snapshot_validation_history,
                best_test_history=snapshot_test_history,
                selected_deterministic_train_history=snapshot_selected_train,
                selected_deterministic_validation_history=snapshot_selected_validation,
                selected_deterministic_test_history=snapshot_selected_test,
            )
        else:
            (
                snapshot_selected_train,
                snapshot_selected_validation,
                snapshot_selected_test,
            ) = self.evaluate_train_validation_test_deterministic(include_test=evaluate_test)
            snapshot_train_history = train_history
            snapshot_validation_history = validation_history
            snapshot_test_history = snapshot_selected_test.copy() if evaluate_test else pd.DataFrame()

        if best_snapshot_output_dir is not None:
            self._write_historical_best_snapshot(
                output_dir=best_snapshot_output_dir,
                training_log=training_log_so_far,
                episode=episode,
                logs=state.logs,
                best_train_history=snapshot_train_history,
                best_validation_history=snapshot_validation_history,
                best_test_history=snapshot_test_history,
                selected_deterministic_train_history=snapshot_selected_train,
                selected_deterministic_validation_history=snapshot_selected_validation,
                selected_deterministic_test_history=snapshot_selected_test,
                selection_metrics=selection_metrics,
                validation_score=candidate_score,
                snapshot_reason=snapshot_reason,
            )

    def _best_snapshot_output_dir(
        self,
        output_dir: str | Path | None,
        *,
        episode: int,
        candidate_score: float,
        is_best_validation: bool,
    ) -> Path | None:
        if output_dir is None:
            return None
        loop = self.config.loop
        if int(episode) < int(loop.best_snapshot_min_episode):
            return None
        if not (
            bool(loop.keep_best_snapshot_tables)
            or bool(loop.keep_best_snapshot_models)
        ):
            return None
        if not is_best_validation and not _selection_metric_within_tolerance(
            candidate_score,
            self._selection_reference_score(),
            self.validation_selection_metric,
            tolerance=float(loop.best_snapshot_score_tolerance),
        ):
            return None
        return Path(output_dir) / "best_snapshots" / f"episode_{int(episode):04d}"

    def _selection_reference_score(self) -> float:
        if self.validation_selection_metric in {"kge", "nse"}:
            return float(self.highest_validation_selection_score)
        return float(self.best_validation_score)

    def _write_historical_best_snapshot(
        self,
        *,
        output_dir: Path,
        training_log: pd.DataFrame,
        episode: int,
        logs: list[dict[str, float | int]],
        best_train_history: pd.DataFrame,
        best_validation_history: pd.DataFrame,
        best_test_history: pd.DataFrame,
        selected_deterministic_train_history: pd.DataFrame,
        selected_deterministic_validation_history: pd.DataFrame,
        selected_deterministic_test_history: pd.DataFrame,
        selection_metrics: dict[str, float],
        validation_score: float,
        snapshot_reason: str,
    ) -> None:
        output_dir.mkdir(parents=True, exist_ok=True)
        if bool(self.config.loop.keep_best_snapshot_tables):
            self._write_best_tables(
                output_dir / "tables",
                training_log=training_log,
                best_train_history=best_train_history,
                best_validation_history=best_validation_history,
                best_test_history=best_test_history,
                selected_deterministic_train_history=selected_deterministic_train_history,
                selected_deterministic_validation_history=selected_deterministic_validation_history,
                selected_deterministic_test_history=selected_deterministic_test_history,
                include_run_name=False,
            )
        if bool(self.config.loop.keep_best_snapshot_models):
            models_dir = output_dir / "models"
            self.save_models(models_dir, suffix="best")
            self.save_training_checkpoint(
                models_dir / "selected_checkpoint.pt",
                episode=episode,
                logs=logs,
                last_train_history=best_train_history,
                last_validation_history=best_validation_history,
                last_test_history=best_test_history,
                best_train_history=best_train_history,
                best_validation_history=best_validation_history,
                best_test_history=best_test_history,
                selected_deterministic_train_history=selected_deterministic_train_history,
                selected_deterministic_validation_history=selected_deterministic_validation_history,
                selected_deterministic_test_history=selected_deterministic_test_history,
                checkpoint_best_validation_rmse=selection_metrics["rmse"],
                checkpoint_best_validation_mae=selection_metrics["mae"],
                checkpoint_best_validation_kge=selection_metrics["kge"],
                checkpoint_best_validation_nse=selection_metrics["nse"],
                checkpoint_best_validation_score=validation_score,
                checkpoint_best_validation_episode=episode,
            )
            self._write_selected_model_manifest(
                models_dir,
                best_validation_episode=episode,
                best_validation_score=validation_score,
                best_validation_rmse=selection_metrics["rmse"],
                best_validation_mae=selection_metrics["mae"],
                best_validation_kge=selection_metrics["kge"],
                best_validation_nse=selection_metrics["nse"],
            )
            self.config.to_json(models_dir / f"{self.config.run_name}_config.json")
        self._write_best_snapshot_manifest(
            output_dir,
            episode=episode,
            selection_metrics=selection_metrics,
            validation_score=validation_score,
            snapshot_reason=snapshot_reason,
        )

    def _write_best_snapshot_manifest(
        self,
        output_dir: Path,
        *,
        episode: int,
        selection_metrics: dict[str, float],
        validation_score: float,
        snapshot_reason: str,
    ) -> None:
        payload = {
            "episode": int(episode),
            "snapshot_reason": snapshot_reason,
            "selection_period": "validation",
            "selection_metric": f"validation_{self._selection_metric_label()}",
            "evaluation_mode": self.config.evaluation.mode,
            "discharge_target_mode": self.config.discharge_target.mode,
            "discharge_target_column": self.config.discharge_target.target_column,
            "actual_discharge_column": self.config.discharge_target.actual_column,
            "selection_score": float(validation_score),
            "selection_rmse": float(selection_metrics["rmse"]),
            "selection_kge": float(selection_metrics["kge"]),
            "selection_nse": float(selection_metrics["nse"]),
            "reference_best_validation_score": float(self._selection_reference_score()),
            "validation_selection_tolerance": float(
                self.config.loop.validation_selection_tolerance
            ),
            "best_snapshot_score_tolerance": float(self.config.loop.best_snapshot_score_tolerance),
            "tables_kept": bool(self.config.loop.keep_best_snapshot_tables),
            "figures_kept": False,
            "models_kept": bool(self.config.loop.keep_best_snapshot_models),
        }
        if self.validation_amplitude_scale is not None:
            payload["validation_amplitude_scale"] = self.validation_amplitude_scale
        if self.config.evaluation.mode == "particle_filter":
            payload["particle_filter"] = {
                "n_particles": self.config.evaluation.particle_filter.n_particles,
                "observation_error_scale_m3s": (
                    self.config.evaluation.particle_filter.observation_error_scale_m3s
                ),
                "resample_ess_ratio": self.config.evaluation.particle_filter.resample_ess_ratio,
                "seed": self.config.evaluation.particle_filter.seed,
                "particle_forecast_weight": (
                    self.config.evaluation.particle_filter.particle_forecast_weight
                ),
                "mixed_forecast_reference": (
                    self.config.evaluation.particle_filter.mixed_forecast_reference
                ),
                "mixed_forecast_linear_ar_lags": (
                    self.config.evaluation.particle_filter.mixed_forecast_linear_ar_lags
                ),
                "mixed_state_reconstruction": (
                    self.config.evaluation.particle_filter.mixed_state_reconstruction
                ),
                "observation_likelihood": self.config.evaluation.particle_filter.observation_likelihood,
                "student_t_degrees_of_freedom": (
                    self.config.evaluation.particle_filter.student_t_degrees_of_freedom
                ),
            }
        path = output_dir / "snapshot.json"
        tmp_path = path.with_name(path.name + ".tmp")
        with tmp_path.open("w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2)
        tmp_path.replace(path)

    def _update_last_histories(
        self,
        *,
        state: _TrainingState,
        episode: int,
        should_evaluate: bool,
        is_terminal_episode: bool,
        train_history: pd.DataFrame,
        validation_history: pd.DataFrame,
        test_history: pd.DataFrame,
        evaluate_test: bool,
    ) -> None:
        state.last_train_history = train_history
        if should_evaluate:
            state.last_validation_history = validation_history
            if evaluate_test:
                state.last_test_history = test_history

    def _save_checkpoint_for_episode(
        self,
        output_dir: str | Path | None,
        *,
        episode: int,
        state: _TrainingState,
        force: bool = False,
    ) -> None:
        if output_dir is None:
            return

        self._maybe_save_numbered_checkpoint(
            output_dir=output_dir,
            episode=episode,
            force=force,
            logs=state.logs,
            last_train_history=state.last_train_history,
            last_validation_history=state.last_validation_history,
            last_test_history=state.last_test_history,
            best_train_history=state.best_train_history,
            best_validation_history=state.best_validation_history,
            best_test_history=state.best_test_history,
            selected_deterministic_train_history=state.selected_deterministic_train_history,
            selected_deterministic_validation_history=state.selected_deterministic_validation_history,
            selected_deterministic_test_history=state.selected_deterministic_test_history,
        )

    def evaluate_validation(self) -> pd.DataFrame:
        if self.config.evaluation.mode == "particle_filter":
            train_state = self._deterministic_spinup_state()
            history, _ = self._run_particle_filter_isolated(
                self.validation_env,
                initial_state=train_state,
            )
            return history
        if self.config.data.validation_spinup:
            spinup_state = self._deterministic_spinup_state()
            self._reset_env_from_state(self.validation_env, spinup_state)
        else:
            self.validation_env.reset()
        return self._rollout_env(self.validation_env)

    def evaluate_test(self) -> pd.DataFrame:
        if self.config.evaluation.mode == "particle_filter":
            train_state = self._deterministic_spinup_state()
            _, ensemble = self._run_particle_filter_isolated(
                self.validation_env,
                initial_state=train_state,
            )
            history, _ = self._run_particle_filter_isolated(
                self.test_env,
                ensemble=ensemble,
            )
            return history
        if self.config.data.validation_spinup:
            train_state = self._deterministic_spinup_state()
            self._reset_env_from_state(self.validation_env, train_state)
        else:
            self.validation_env.reset()
        self._rollout_env(self.validation_env)
        validation_state = self.validation_env.state_snapshot()
        self._reset_env_from_state(self.test_env, validation_state)
        return self._rollout_env(self.test_env)

    def _run_particle_filter_isolated(
        self,
        environment: SACEnvironment,
        *,
        initial_state=None,
        ensemble=None,
        particle_filter_config=None,
        linear_ar_forecaster=None,
    ):
        """Run validation/test particle filtering without advancing training RNG streams."""

        cpu_rng_state = torch.random.get_rng_state()
        cuda_rng_states = torch.cuda.get_rng_state_all() if torch.cuda.is_available() else []
        try:
            return run_particle_filter(
                self,
                environment,
                config=(
                    self.config.evaluation.particle_filter
                    if particle_filter_config is None
                    else particle_filter_config
                ),
                initial_state=initial_state,
                ensemble=ensemble,
                linear_ar_forecaster=linear_ar_forecaster,
            )
        finally:
            torch.random.set_rng_state(cpu_rng_state)
            if torch.cuda.is_available():
                torch.cuda.set_rng_state_all(cuda_rng_states)

    def evaluate_post_training_particle_filter(
        self,
        particle_filter_config,
        *,
        separate_train_ensemble: bool = True,
    ) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
        """Evaluate the selected actor without affecting SAC training or selection."""

        if not separate_train_ensemble:
            raise ValueError("Post-training particle evaluation requires a separate training ensemble.")
        linear_ar_forecaster = None
        if particle_filter_config.mixed_forecast_reference == "linear_ar":
            linear_ar_forecaster = fit_linear_autoregressive_forecaster(
                self.train_env.dataset.q_target_m3s.to_numpy(dtype=float),
                self.train_env.active_indices,
                particle_filter_config.mixed_forecast_linear_ar_lags,
            )
        train_history, _ = self._run_particle_filter_isolated(
            self.train_env,
            particle_filter_config=particle_filter_config,
            linear_ar_forecaster=linear_ar_forecaster,
        )
        train_state = self._deterministic_spinup_state()
        validation_history, ensemble = self._run_particle_filter_isolated(
            self.validation_env,
            initial_state=train_state,
            particle_filter_config=particle_filter_config,
            linear_ar_forecaster=linear_ar_forecaster,
        )
        test_history, _ = self._run_particle_filter_isolated(
            self.test_env,
            ensemble=ensemble,
            particle_filter_config=particle_filter_config,
            linear_ar_forecaster=linear_ar_forecaster,
        )
        return train_history, validation_history, test_history

    def evaluate_train_validation_test_deterministic(
        self,
        *,
        include_test: bool = True,
    ) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
        """Roll the current actor deterministically through train, validation, and test."""
        self.train_env.reset()
        train_history = self._rollout_env(self.train_env)
        self._reset_env_from_state(self.validation_env, self.train_env.state_snapshot())
        validation_history = self._rollout_env(self.validation_env)
        if not include_test:
            return train_history, validation_history, pd.DataFrame()

        self._reset_env_from_state(self.test_env, self.validation_env.state_snapshot())
        test_history = self._rollout_env(self.test_env)
        return train_history, validation_history, test_history

    def _rollout_env(self, env: SACEnvironment) -> pd.DataFrame:
        observation = env._observation.copy()
        done = False
        while not done:
            action = self.agent.select_action(observation, deterministic=True)
            result = env.step(action)
            observation = result.observation
            done = result.done
        return env.history_frame()

    def _reset_env_from_state(self, env: SACEnvironment, state) -> None:
        env.reset(
            initial_tank_state=state.tank_state,
            initial_coefficient_history=state.coefficient_history,
            initial_global_coefficient_history=state.global_coefficient_history,
        )

    def _deterministic_spinup_state(self):
        return self._rollout_state(self.train_env)

    def _rollout_state(self, env: SACEnvironment):
        observation = env.reset()
        done = False
        while not done:
            action = self.agent.select_action(observation, deterministic=True)
            result = env.step(action)
            observation = result.observation
            done = result.done
        return env.state_snapshot()

    def save_models(self, output_dir: str | Path, *, suffix: str) -> None:
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        torch.save(self.agent.actor.state_dict(), output_dir / f"actor_{suffix}.pt")
        torch.save(self.agent.critic1.state_dict(), output_dir / f"critic1_{suffix}.pt")
        torch.save(self.agent.critic2.state_dict(), output_dir / f"critic2_{suffix}.pt")

    def save_training_checkpoint(
        self,
        path: str | Path,
        *,
        episode: int,
        logs: list[dict[str, float | int]],
        last_train_history: pd.DataFrame,
        last_validation_history: pd.DataFrame,
        last_test_history: pd.DataFrame,
        best_train_history: pd.DataFrame,
        best_validation_history: pd.DataFrame,
        best_test_history: pd.DataFrame,
        selected_deterministic_train_history: pd.DataFrame,
        selected_deterministic_validation_history: pd.DataFrame,
        selected_deterministic_test_history: pd.DataFrame,
        checkpoint_best_validation_rmse: float | None = None,
        checkpoint_best_validation_mae: float | None = None,
        checkpoint_best_validation_kge: float | None = None,
        checkpoint_best_validation_nse: float | None = None,
        checkpoint_best_validation_score: float | None = None,
        checkpoint_best_validation_episode: int | None = None,
    ) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        best_validation_rmse = (
            self.best_validation_rmse
            if checkpoint_best_validation_rmse is None
            else checkpoint_best_validation_rmse
        )
        best_validation_mae = (
            self.best_validation_mae
            if checkpoint_best_validation_mae is None
            else checkpoint_best_validation_mae
        )
        best_validation_kge = (
            self.best_validation_kge
            if checkpoint_best_validation_kge is None
            else checkpoint_best_validation_kge
        )
        best_validation_nse = (
            self.best_validation_nse
            if checkpoint_best_validation_nse is None
            else checkpoint_best_validation_nse
        )
        best_validation_score = (
            self.best_validation_score
            if checkpoint_best_validation_score is None
            else checkpoint_best_validation_score
        )
        best_validation_episode = (
            self.best_validation_episode
            if checkpoint_best_validation_episode is None
            else checkpoint_best_validation_episode
        )
        checkpoint = {
            "version": 1,
            "episode": int(episode),
            "config": self.config.to_dict(),
            "agent": self.agent.state_dict(),
            "buffer": self.buffer.state_dict(),
            "normalizer": (
                self.train_env.normalizer.state_dict()
                if self.train_env.normalizer is not None
                else None
            ),
            "trainer_rng_state": self.rng.bit_generator.state,
            "numpy_rng_state": np.random.get_state(),
            "python_rng_state": random.getstate(),
            "torch_rng_state": torch.random.get_rng_state(),
            "torch_cuda_rng_state": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
            "logs": list(logs),
            "last_train_history": last_train_history.copy(),
            "last_validation_history": last_validation_history.copy(),
            "last_test_history": last_test_history.copy(),
            "best_train_history": best_train_history.copy(),
            "best_validation_history": best_validation_history.copy(),
            "best_test_history": best_test_history.copy(),
            "selected_deterministic_train_history": selected_deterministic_train_history.copy(),
            "selected_deterministic_validation_history": selected_deterministic_validation_history.copy(),
            "selected_deterministic_test_history": selected_deterministic_test_history.copy(),
            "validation_selection_metric": self.validation_selection_metric,
            "best_validation_rmse": float(best_validation_rmse),
            "best_validation_mae": float(best_validation_mae),
            "best_validation_kge": float(best_validation_kge),
            "best_validation_nse": float(best_validation_nse),
            "best_validation_score": float(best_validation_score),
            "highest_validation_selection_score": float(self.highest_validation_selection_score),
            "best_validation_episode": int(best_validation_episode),
        }
        tmp_path = path.with_name(path.name + ".tmp")
        torch.save(checkpoint, tmp_path)
        tmp_path.replace(path)

    def _maybe_save_numbered_checkpoint(
        self,
        output_dir: str | Path,
        *,
        episode: int,
        force: bool = False,
        logs: list[dict[str, float | int]],
        last_train_history: pd.DataFrame,
        last_validation_history: pd.DataFrame,
        last_test_history: pd.DataFrame,
        best_train_history: pd.DataFrame,
        best_validation_history: pd.DataFrame,
        best_test_history: pd.DataFrame,
        selected_deterministic_train_history: pd.DataFrame,
        selected_deterministic_validation_history: pd.DataFrame,
        selected_deterministic_test_history: pd.DataFrame,
    ) -> None:
        interval = int(self.config.loop.checkpoint_interval)
        should_save = force or episode == self.config.loop.episodes or (interval > 0 and episode % interval == 0)
        if not should_save:
            return
        checkpoints_dir = Path(output_dir) / "checkpoints"
        checkpoint_path = checkpoints_dir / f"episode_{episode:04d}.pt"
        self.save_training_checkpoint(
            checkpoint_path,
            episode=episode,
            logs=logs,
            last_train_history=last_train_history,
            last_validation_history=last_validation_history,
            last_test_history=last_test_history,
            best_train_history=best_train_history,
            best_validation_history=best_validation_history,
            best_test_history=best_test_history,
            selected_deterministic_train_history=selected_deterministic_train_history,
            selected_deterministic_validation_history=selected_deterministic_validation_history,
            selected_deterministic_test_history=selected_deterministic_test_history,
        )
        self._prune_old_checkpoints(checkpoints_dir, keep_path=checkpoint_path)

    def _prune_old_checkpoints(self, checkpoints_dir: Path, *, keep_path: Path) -> None:
        keep_path = keep_path.resolve()
        for path in checkpoints_dir.glob("episode_*.pt"):
            if path.resolve() != keep_path:
                path.unlink(missing_ok=True)

    def load_training_checkpoint(self, path: str | Path) -> dict:
        checkpoint = torch.load(Path(path), map_location="cpu", weights_only=False)
        if int(checkpoint.get("version", 0)) != 1:
            raise ValueError("Unsupported SAC checkpoint version.")
        _assert_resume_config_compatible(checkpoint["config"], self.config.to_dict())
        self.agent.load_state_dict(checkpoint["agent"])
        self.buffer.load_state_dict(checkpoint["buffer"])
        self._apply_checkpoint_normalizer(checkpoint)
        self._restore_rng_state(checkpoint)
        self.best_validation_rmse = float(checkpoint.get("best_validation_rmse", np.nan))
        self.best_validation_mae = float(checkpoint.get("best_validation_mae", np.nan))
        self.best_validation_kge = float(checkpoint.get("best_validation_kge", np.nan))
        self.best_validation_nse = float(checkpoint.get("best_validation_nse", np.nan))
        self.best_validation_score = _checkpoint_best_score(
            checkpoint,
            self.validation_selection_metric,
            self.best_validation_rmse,
            self.best_validation_mae,
            self.best_validation_nse,
            self.best_validation_kge,
        )
        self.highest_validation_selection_score = _checkpoint_highest_validation_selection_score(
            checkpoint,
            self._selection_metric_label(),
            self.best_validation_score,
        )
        self.best_validation_episode = int(checkpoint["best_validation_episode"])
        return checkpoint

    def _restore_rng_state(self, checkpoint: dict) -> None:
        self.rng.bit_generator.state = checkpoint["trainer_rng_state"]
        np.random.set_state(checkpoint["numpy_rng_state"])
        random.setstate(checkpoint["python_rng_state"])
        torch.random.set_rng_state(checkpoint["torch_rng_state"].cpu())
        if torch.cuda.is_available() and checkpoint["torch_cuda_rng_state"]:
            torch.cuda.set_rng_state_all(checkpoint["torch_cuda_rng_state"])

    def _apply_checkpoint_normalizer(self, checkpoint: dict) -> None:
        normalizer_state = checkpoint.get("normalizer")
        if normalizer_state is None:
            return
        normalizer = FeatureNormalizer.from_state_dict(normalizer_state)
        self.train_env.normalizer = normalizer
        self.validation_env.normalizer = normalizer
        self.test_env.normalizer = normalizer
        self.train_env.reset()
        self.validation_env.reset()
        self.test_env.reset()

    def write_outputs(
        self,
        output_dir: str | Path,
        training_log: pd.DataFrame,
        train_history: pd.DataFrame,
        validation_history: pd.DataFrame,
        test_history: pd.DataFrame,
        best_train_history: pd.DataFrame,
        best_validation_history: pd.DataFrame,
        best_test_history: pd.DataFrame,
        selected_deterministic_train_history: pd.DataFrame,
        selected_deterministic_validation_history: pd.DataFrame,
        selected_deterministic_test_history: pd.DataFrame,
    ) -> None:
        output_dir = Path(output_dir)
        tables_dir = output_dir / "tables"
        models_dir = output_dir / "models"
        tables_dir.mkdir(parents=True, exist_ok=True)
        models_dir.mkdir(parents=True, exist_ok=True)

        training_log.to_csv(tables_dir / f"{self.config.run_name}_log.csv", index=False)
        train_history.to_csv(tables_dir / f"{self.config.run_name}_train_last_episode.csv", index=False)
        validation_history.to_csv(tables_dir / f"{self.config.run_name}_validation_last_episode.csv", index=False)
        test_history.to_csv(tables_dir / f"{self.config.run_name}_test_last_episode.csv", index=False)
        best_train_history.to_csv(tables_dir / f"{self.config.run_name}_train_best_episode.csv", index=False)
        best_validation_history.to_csv(tables_dir / f"{self.config.run_name}_validation_best_episode.csv", index=False)
        best_test_history.to_csv(tables_dir / f"{self.config.run_name}_test_best_episode.csv", index=False)
        selected_deterministic_train_history.to_csv(
            tables_dir / f"{self.config.run_name}_train_selected_deterministic.csv",
            index=False,
        )
        selected_deterministic_validation_history.to_csv(
            tables_dir / f"{self.config.run_name}_validation_selected_deterministic.csv",
            index=False,
        )
        selected_deterministic_test_history.to_csv(
            tables_dir / f"{self.config.run_name}_test_selected_deterministic.csv",
            index=False,
        )
        discharge_metrics_table("last", train_history, validation_history, test_history).to_csv(
            tables_dir / f"{self.config.run_name}_last_metrics.csv",
            index=False,
        )
        discharge_metrics_table("best", best_train_history, best_validation_history, best_test_history).to_csv(
            tables_dir / f"{self.config.run_name}_best_metrics.csv",
            index=False,
        )
        discharge_metrics_table(
            "selected_deterministic",
            selected_deterministic_train_history,
            selected_deterministic_validation_history,
            selected_deterministic_test_history,
        ).to_csv(
            tables_dir / f"{self.config.run_name}_selected_deterministic_metrics.csv",
            index=False,
        )
        self._write_restored_actual_outputs(
            tables_dir,
            selected_deterministic_train_history,
            selected_deterministic_validation_history,
            selected_deterministic_test_history,
        )
        self.save_models(models_dir, suffix="last")
        self._write_selected_model_manifest(models_dir)
        self.config.to_json(models_dir / f"{self.config.run_name}_config.json")

    def write_best_outputs(
        self,
        output_dir: str | Path,
        training_log: pd.DataFrame,
        best_train_history: pd.DataFrame,
        best_validation_history: pd.DataFrame,
        best_test_history: pd.DataFrame,
        selected_deterministic_train_history: pd.DataFrame,
        selected_deterministic_validation_history: pd.DataFrame,
        selected_deterministic_test_history: pd.DataFrame,
    ) -> None:
        output_dir = Path(output_dir)
        tables_dir = output_dir / "tables"
        models_dir = output_dir / "models"
        tables_dir.mkdir(parents=True, exist_ok=True)
        models_dir.mkdir(parents=True, exist_ok=True)

        self._write_best_tables(
            tables_dir,
            training_log=training_log,
            best_train_history=best_train_history,
            best_validation_history=best_validation_history,
            best_test_history=best_test_history,
            selected_deterministic_train_history=selected_deterministic_train_history,
            selected_deterministic_validation_history=selected_deterministic_validation_history,
            selected_deterministic_test_history=selected_deterministic_test_history,
        )
        self.save_models(models_dir, suffix="best")
        self._write_selected_model_manifest(models_dir)
        self.config.to_json(models_dir / f"{self.config.run_name}_config.json")

    def _write_best_tables(
        self,
        tables_dir: str | Path,
        *,
        training_log: pd.DataFrame,
        best_train_history: pd.DataFrame,
        best_validation_history: pd.DataFrame,
        best_test_history: pd.DataFrame,
        selected_deterministic_train_history: pd.DataFrame,
        selected_deterministic_validation_history: pd.DataFrame,
        selected_deterministic_test_history: pd.DataFrame,
        include_run_name: bool = True,
    ) -> None:
        tables_dir = Path(tables_dir)
        tables_dir.mkdir(parents=True, exist_ok=True)
        prefix = f"{self.config.run_name}_" if include_run_name else ""
        self._write_csv_atomic(training_log, tables_dir / f"{prefix}log.csv")
        self._write_csv_atomic(best_train_history, tables_dir / f"{prefix}train_best_episode.csv")
        self._write_csv_atomic(
            best_validation_history,
            tables_dir / f"{prefix}validation_best_episode.csv",
        )
        self._write_csv_atomic(
            best_test_history,
            tables_dir / f"{prefix}test_best_episode.csv",
        )
        self._write_csv_atomic(
            selected_deterministic_train_history,
            tables_dir / f"{prefix}train_selected_deterministic.csv",
        )
        self._write_csv_atomic(
            selected_deterministic_validation_history,
            tables_dir / f"{prefix}validation_selected_deterministic.csv",
        )
        self._write_csv_atomic(
            selected_deterministic_test_history,
            tables_dir / f"{prefix}test_selected_deterministic.csv",
        )
        self._write_csv_atomic(
            discharge_metrics_table("best", best_train_history, best_validation_history, best_test_history),
            tables_dir / f"{prefix}best_metrics.csv",
        )
        self._write_csv_atomic(
            discharge_metrics_table(
                "selected_deterministic",
                selected_deterministic_train_history,
                selected_deterministic_validation_history,
                selected_deterministic_test_history,
            ),
            tables_dir / f"{prefix}selected_deterministic_metrics.csv",
        )
        self._write_restored_actual_outputs(
            tables_dir,
            selected_deterministic_train_history,
            selected_deterministic_validation_history,
            selected_deterministic_test_history,
            prefix=prefix,
        )

    def _write_restored_actual_outputs(
        self,
        tables_dir: Path,
        train_history: pd.DataFrame,
        validation_history: pd.DataFrame,
        test_history: pd.DataFrame,
        *,
        prefix: str | None = None,
    ) -> None:
        if (
            self.config.discharge_target.mode != "reconstructed_no_human"
            or not self.config.discharge_target.evaluate_restored_actual
        ):
            return
        resolved_prefix = f"{self.config.run_name}_" if prefix is None else prefix
        restored_train = restored_actual_history(train_history)
        restored_validation = restored_actual_history(validation_history)
        restored_test = restored_actual_history(test_history)
        self._write_csv_atomic(
            restored_train,
            tables_dir / f"{resolved_prefix}train_selected_restored_actual.csv",
        )
        self._write_csv_atomic(
            restored_validation,
            tables_dir / f"{resolved_prefix}validation_selected_restored_actual.csv",
        )
        self._write_csv_atomic(
            restored_test,
            tables_dir / f"{resolved_prefix}test_selected_restored_actual.csv",
        )
        self._write_csv_atomic(
            restored_actual_metrics_table(
                "selected_restored_actual",
                restored_train,
                restored_validation,
                restored_test,
            ),
            tables_dir / f"{resolved_prefix}selected_restored_actual_metrics.csv",
        )

    def _write_csv_atomic(self, frame: pd.DataFrame, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = path.with_name(path.name + ".tmp")
        frame.to_csv(tmp_path, index=False)
        tmp_path.replace(path)

    def _run_training_episode(self) -> tuple[pd.DataFrame, dict[str, float | int]]:
        observation = self.train_env.reset(
            **self._training_reset_kwargs(),
            record_detail=False,
        )
        done = False
        losses: list[dict[str, float]] = []
        replay_added_steps = 0
        replay_skipped_steps = 0
        trajectory_window: list[_EpisodeTransition] = []
        n_step_window: list[_EpisodeTransition] = []
        trajectory_enabled = bool(self.config.environment.trajectory_reward.enabled)
        n_step_horizon = int(self.config.agent.n_step_return_horizon)

        while not done:
            date = pd.Timestamp(self.train_env.dataset.dates[self.train_env.step_index])
            use_for_replay = self._use_transition_for_replay(date)
            if len(self.buffer) < self.config.loop.random_action_steps:
                action = self.rng.normal(
                    loc=0.0,
                    scale=self.config.loop.random_action_scale,
                    size=self.train_env.action_dim,
                )
                action = np.clip(action, -1.0, 1.0)
            else:
                action = self.agent.select_action(observation, deterministic=False)

            result = self.train_env.step(action)
            record = self.train_env.records[-1]
            record["reward_local"] = float(result.reward)
            record["reward_trajectory"] = 0.0
            record["trajectory_kge"] = np.nan
            if trajectory_enabled and use_for_replay:
                trajectory_window.append(
                    _EpisodeTransition(
                        date=date,
                        observation=np.asarray(observation, dtype=np.float32).copy(),
                        action=np.asarray(action, dtype=np.float32).copy(),
                        local_reward=float(result.reward),
                        next_observation=np.asarray(result.observation, dtype=np.float32).copy(),
                        done=bool(result.done),
                        qsim_m3s=float(result.info["Qsim_m3s"]),
                        qtarget_m3s=float(result.info["Qtarget_m3s"]),
                        record_index=len(self.train_env.records) - 1,
                    )
                )
                if date.month == 12:
                    replay_added_steps = self._flush_trajectory_window(
                        trajectory_window,
                        replay_added_steps,
                        losses,
                    )
                    trajectory_window.clear()
            elif use_for_replay:
                n_step_window.append(
                    _EpisodeTransition(
                        date=date,
                        observation=np.asarray(observation, dtype=np.float32).copy(),
                        action=np.asarray(action, dtype=np.float32).copy(),
                        local_reward=float(result.reward),
                        next_observation=np.asarray(result.observation, dtype=np.float32).copy(),
                        done=bool(result.done),
                        qsim_m3s=float(result.info["Qsim_m3s"]),
                        qtarget_m3s=float(result.info["Qtarget_m3s"]),
                        record_index=len(self.train_env.records) - 1,
                    )
                )
                if len(n_step_window) >= n_step_horizon:
                    replay_added_steps = self._store_n_step_transition(
                        n_step_window[:n_step_horizon],
                        replay_added_steps=replay_added_steps,
                        losses=losses,
                    )
                    del n_step_window[0]
            else:
                replay_added_steps = self._flush_n_step_window(
                    n_step_window,
                    replay_added_steps=replay_added_steps,
                    losses=losses,
                    force_done=True,
                )
                replay_skipped_steps += 1
            observation = result.observation
            done = result.done

        if trajectory_window:
            replay_added_steps = self._flush_trajectory_window(
                trajectory_window,
                replay_added_steps,
                losses,
            )
        if n_step_window:
            replay_added_steps = self._flush_n_step_window(
                n_step_window,
                replay_added_steps=replay_added_steps,
                losses=losses,
                force_done=False,
            )

        loss_summary = _summarize_losses(losses)
        loss_summary["replay_added_steps"] = replay_added_steps
        loss_summary["replay_skipped_steps"] = replay_skipped_steps
        return self.train_env.history_frame(), loss_summary

    def _flush_n_step_window(
        self,
        transitions: list[_EpisodeTransition],
        *,
        replay_added_steps: int,
        losses: list[dict[str, float]],
        force_done: bool,
    ) -> int:
        while transitions:
            replay_added_steps = self._store_n_step_transition(
                transitions,
                replay_added_steps=replay_added_steps,
                losses=losses,
                force_done=force_done,
            )
            del transitions[0]
        return replay_added_steps

    def _store_n_step_transition(
        self,
        transitions: list[_EpisodeTransition],
        *,
        replay_added_steps: int,
        losses: list[dict[str, float]],
        force_done: bool = False,
    ) -> int:
        if not transitions:
            raise ValueError("Cannot store an empty n-step transition.")
        gamma = float(self.config.agent.gamma)
        first = transitions[0]
        last = transitions[-1]
        cumulative_reward = sum(
            gamma**offset * transition.local_reward
            for offset, transition in enumerate(transitions)
        )
        return self._store_replay_transition(
            observation=first.observation,
            action=first.action,
            reward=float(cumulative_reward),
            next_observation=last.next_observation,
            done=bool(force_done or last.done),
            discount=gamma**len(transitions),
            replay_added_steps=replay_added_steps,
            losses=losses,
        )

    def _flush_trajectory_window(
        self,
        transitions: list[_EpisodeTransition],
        replay_added_steps: int,
        losses: list[dict[str, float]],
    ) -> int:
        if not transitions:
            return replay_added_steps
        months = tuple(transition.date.month for transition in transitions)
        complete_calendar_year = len(transitions) == 12 and months == tuple(range(1, 13))
        if not complete_calendar_year:
            for transition in transitions:
                replay_added_steps = self._store_replay_transition(
                    observation=transition.observation,
                    action=transition.action,
                    reward=transition.local_reward,
                    next_observation=transition.next_observation,
                    done=transition.done,
                    discount=float(self.config.agent.gamma),
                    replay_added_steps=replay_added_steps,
                    losses=losses,
                )
            return replay_added_steps

        trajectory_kge = kling_gupta_efficiency(
            [transition.qsim_m3s for transition in transitions],
            [transition.qtarget_m3s for transition in transitions],
        )
        trajectory_reward = (
            float(self.config.environment.trajectory_reward.weight) * trajectory_kge
            if np.isfinite(trajectory_kge)
            else 0.0
        )
        year_end_record = self.train_env.records[transitions[-1].record_index]
        year_end_record["reward_trajectory"] = trajectory_reward
        year_end_record["trajectory_kge"] = trajectory_kge
        year_end_record["reward"] = float(year_end_record["reward_local"] + trajectory_reward)

        gamma = float(self.config.agent.gamma)
        for start, transition in enumerate(transitions):
            n_steps = len(transitions) - start
            cumulative_reward = sum(
                gamma**offset * later.local_reward
                for offset, later in enumerate(transitions[start:])
            )
            cumulative_reward += gamma ** (n_steps - 1) * trajectory_reward
            replay_added_steps = self._store_replay_transition(
                observation=transition.observation,
                action=transition.action,
                reward=float(cumulative_reward),
                next_observation=transitions[-1].next_observation,
                done=transitions[-1].done,
                discount=gamma**n_steps,
                replay_added_steps=replay_added_steps,
                losses=losses,
            )
        return replay_added_steps

    def _store_replay_transition(
        self,
        *,
        observation,
        action,
        reward: float,
        next_observation,
        done: bool,
        discount: float,
        replay_added_steps: int,
        losses: list[dict[str, float]],
    ) -> int:
        self.buffer.add(
            observation,
            action,
            reward,
            next_observation,
            done,
            discount=discount,
        )
        replay_added_steps += 1
        if (
            replay_added_steps % self.config.loop.update_interval_steps == 0
            and len(self.buffer) >= self.config.loop.learning_starts
            and len(self.buffer) >= self.config.loop.batch_size
        ):
            for _ in range(self.config.loop.updates_per_step):
                batch = self.buffer.sample(
                    self.config.loop.batch_size,
                    device=self.config.agent.device,
                )
                losses.append(self.agent.update(batch))
        return replay_added_steps

    def _environment_config(
        self,
        period: str,
        start_date: str,
        end_date: str,
    ) -> SACEnvironmentConfig:
        period_lags = self.config.environment.discharge_history_lags_by_period
        discharge_history_lags = (
            self.config.environment.discharge_history_lags
            if period_lags is None
            else period_lags[period]
        )
        return replace(
            self.config.environment,
            start_date=start_date,
            end_date=end_date,
            discharge_history_lags=discharge_history_lags,
        )

    def _use_transition_for_replay(self, date: pd.Timestamp) -> bool:
        return int(date.year) not in self._excluded_replay_years

    def _training_reset_kwargs(self) -> dict[str, object]:
        storage_noise = float(self.config.environment.reset_storage_noise)
        if storage_noise <= 0:
            return {}
        return {"initial_tank_state": self._noisy_initial_tank_state(storage_noise)}

    def _noisy_initial_tank_state(self, noise: float) -> object:
        n = self.train_env.dataset.n_subregions
        parameterization = self.train_env.parameterization
        noisy_storages = {
            name: self._perturb_and_clip(
                np.full(n, parameterization.initial_storages_mm[name], dtype=float),
                noise,
                lower=0.0,
                upper=np.inf,
            )
            for name in self.train_env.tank_model.spec.initial_storage_names
        }
        return self.train_env.tank_model.create_state(n, noisy_storages)

    def _perturb_and_clip(self, values: np.ndarray, noise: float, *, lower: float, upper: float) -> np.ndarray:
        factors = self.rng.uniform(1.0 - noise, 1.0 + noise, size=values.shape)
        return np.clip(values * factors, lower, upper)

    def _write_selected_model_manifest(
        self,
        models_dir: Path,
        *,
        best_validation_episode: int | None = None,
        best_validation_score: float | None = None,
        best_validation_rmse: float | None = None,
        best_validation_mae: float | None = None,
        best_validation_kge: float | None = None,
        best_validation_nse: float | None = None,
    ) -> None:
        best_validation_episode = (
            self.best_validation_episode
            if best_validation_episode is None
            else best_validation_episode
        )
        best_validation_score = (
            self.best_validation_score
            if best_validation_score is None
            else best_validation_score
        )
        best_validation_rmse = (
            self.best_validation_rmse
            if best_validation_rmse is None
            else best_validation_rmse
        )
        best_validation_mae = (
            self.best_validation_mae
            if best_validation_mae is None
            else best_validation_mae
        )
        best_validation_kge = (
            self.best_validation_kge
            if best_validation_kge is None
            else best_validation_kge
        )
        best_validation_nse = (
            self.best_validation_nse
            if best_validation_nse is None
            else best_validation_nse
        )
        selected = {
            "selected_suffix": "best",
            "best_validation_episode": int(best_validation_episode),
            "selection_period": "validation",
            "selection_metric": f"validation_{self._selection_metric_label()}",
            "evaluation_mode": self.config.evaluation.mode,
            "selection_strategy": (
                "selection_tolerance_then_rmse"
                if self.validation_selection_metric in {"kge", "nse"}
                else "single_metric"
            ),
            "validation_selection_tolerance": float(
                self.config.loop.validation_selection_tolerance
            ),
            "highest_validation_selection_score": float(
                self.highest_validation_selection_score
            ),
            "best_validation_score": float(best_validation_score),
            "best_validation_rmse": float(best_validation_rmse),
            "best_validation_mae": float(best_validation_mae),
            "best_validation_kge": float(best_validation_kge),
            "best_validation_nse": float(best_validation_nse),
            "actor": "actor_best.pt",
            "critic1": "critic1_best.pt",
            "critic2": "critic2_best.pt",
            "selected_checkpoint": "selected_checkpoint.pt",
            "selected_deterministic_tables": {
                "train": f"{self.config.run_name}_train_selected_deterministic.csv",
                "validation": f"{self.config.run_name}_validation_selected_deterministic.csv",
                "test": f"{self.config.run_name}_test_selected_deterministic.csv",
                "metrics": f"{self.config.run_name}_selected_deterministic_metrics.csv",
            },
            "note": (
                (
                    f"Use the checkpoint with the lowest validation RMSE among candidates "
                    f"within the configured tolerance of the highest validation {self._selection_metric_label().upper()}. "
                    if self.validation_selection_metric in {"kge", "nse"}
                    else f"Use the checkpoint selected by validation {self.validation_selection_metric.upper()}. "
                )
                + "The selected deterministic tables roll this actor through train, validation, "
                "and test with deterministic actions. "
                "Test metrics are recorded for reporting."
            ),
        }
        if self.validation_amplitude_scale is not None:
            selected["validation_amplitude_scale"] = self.validation_amplitude_scale
            selected["selection_target"] = "observed_with_training_annual_amplitude"
            selected["note"] += (
                " Best validation metrics use the scaled target; the deterministic tables are unchanged."
            )
        if (
            self.config.discharge_target.mode == "reconstructed_no_human"
            and self.config.discharge_target.evaluate_restored_actual
        ):
            selected["selected_restored_actual_tables"] = {
                "train": f"{self.config.run_name}_train_selected_restored_actual.csv",
                "validation": f"{self.config.run_name}_validation_selected_restored_actual.csv",
                "test": f"{self.config.run_name}_test_selected_restored_actual.csv",
                "metrics": f"{self.config.run_name}_selected_restored_actual_metrics.csv",
            }
        with (models_dir / "selected_model.json").open("w", encoding="utf-8") as f:
            json.dump(selected, f, indent=2)


def _empty_metrics() -> dict[str, float]:
    return {"rmse": np.nan, "mae": np.nan, "nse": np.nan, "kge": np.nan}


def _reward_sum(history: pd.DataFrame) -> float:
    if "reward" not in history:
        return float("nan")
    return float(history["reward"].sum())


def _finite_column_mean(history: pd.DataFrame, column: str) -> float:
    if column not in history:
        return float("nan")
    values = pd.to_numeric(history[column], errors="coerce")
    return float(values.mean()) if values.notna().any() else float("nan")


def _column_sum(history: pd.DataFrame, column: str) -> float:
    if column not in history:
        return 0.0
    return float(pd.to_numeric(history[column], errors="coerce").fillna(0.0).sum())


def _summarize_losses(losses: list[dict[str, float]]) -> dict[str, float]:
    if not losses:
        return {
            "critic1_loss": np.nan,
            "critic2_loss": np.nan,
            "actor_loss": np.nan,
            "alpha_loss": np.nan,
            "alpha": np.nan,
            "updates": 0,
        }
    frame = pd.DataFrame(losses)
    means = frame.mean(numeric_only=True).to_dict()
    return {
        "critic1_loss": float(means["critic1_loss"]),
        "critic2_loss": float(means["critic2_loss"]),
        "actor_loss": float(means["actor_loss"]),
        "alpha_loss": float(means["alpha_loss"]),
        "alpha": float(frame["alpha"].iloc[-1]),
        "updates": int(len(losses)),
    }


def _format_progress(
    row: dict[str, float | int],
    episodes: int,
    selection_metric: str,
    best_validation_score: float,
) -> str:
    metric_label = selection_metric.upper()
    scaled = f"val scaled NSE {_format_float(row['val_scaled_nse'])} | " if "val_scaled_nse" in row else ""
    return (
        f"Episode {int(row['episode'])}/{episodes} | "
        f"train reward {float(row['train_reward_sum']):.2f} | "
        f"val RMSE {_format_float(row.get('val_rmse', np.nan))} | "
        f"val MAE {_format_float(row.get('val_mae', np.nan))} | "
        f"train NSE {_format_float(row['train_nse'])} | "
        f"val NSE {_format_float(row['val_nse'])} | "
        f"{scaled}"
        f"test NSE {_format_float(row.get('test_nse', np.nan))} | "
        f"val KGE {_format_float(row.get('val_kge', np.nan))} | "
        f"best val {metric_label} {_format_float(best_validation_score)} | "
        f"buffer {int(row['buffer_size'])} | "
        f"replay skipped {int(row.get('replay_skipped_steps', 0))} | "
        f"updates {int(row['updates'])}"
    )


def _format_float(value) -> str:
    if pd.isna(value):
        return "nan"
    return f"{float(value):.4f}"


def _normalize_validation_metric(metric: str) -> str:
    metric = str(metric).strip().lower()
    if metric not in {"rmse", "mae", "nse", "kge"}:
        raise ValueError(
            "validation_selection_metric must be one of: rmse, mae, nse, kge. "
            f"Got {metric!r}."
        )
    return metric


def _initial_best_score(metric: str) -> float:
    return np.inf if metric in {"rmse", "mae"} else -np.inf


def _selection_metric_value(metrics: dict[str, float], metric: str) -> float:
    return float(metrics.get(metric, np.nan))


def _metric_from_log_row(row: dict[str, float | int], metric: str) -> float:
    return float(row.get(f"val_{metric}", np.nan))


def _checkpoint_best_score(
    checkpoint: dict,
    metric: str,
    best_validation_rmse: float,
    best_validation_mae: float,
    best_validation_nse: float,
    best_validation_kge: float,
) -> float:
    if "best_validation_score" in checkpoint:
        return float(checkpoint["best_validation_score"])
    values = {
        "rmse": best_validation_rmse,
        "mae": best_validation_mae,
        "nse": best_validation_nse,
        "kge": best_validation_kge,
    }
    value = float(values.get(metric, np.nan))
    return value if np.isfinite(value) else _initial_best_score(metric)


def _checkpoint_highest_validation_selection_score(
    checkpoint: dict,
    metric: str,
    selected_score: float,
) -> float:
    saved = float(checkpoint.get("highest_validation_selection_score", np.nan))
    if np.isfinite(saved):
        return saved
    candidates = [float(selected_score)]
    candidates.extend(float(row.get(f"val_{metric}", np.nan)) for row in checkpoint.get("logs", []))
    finite = [value for value in candidates if np.isfinite(value)]
    return max(finite, default=-np.inf)


def _score_rmse_candidate_preferred(
    *,
    candidate_score: float,
    candidate_rmse: float,
    highest_score: float,
    selected_score: float,
    selected_rmse: float,
    has_selected: bool,
    tolerance: float,
) -> bool:
    candidate_score = float(candidate_score)
    candidate_rmse = float(candidate_rmse)
    highest_score = float(highest_score)
    selected_score = float(selected_score)
    selected_rmse = float(selected_rmse)
    tolerance = float(tolerance)
    if not np.isfinite(candidate_score) or not np.isfinite(candidate_rmse):
        return False
    if not has_selected or not np.isfinite(selected_score) or not np.isfinite(selected_rmse):
        return True
    threshold = highest_score - tolerance
    if candidate_score < threshold:
        return False
    if selected_score < threshold:
        return True
    if candidate_rmse != selected_rmse:
        return candidate_rmse < selected_rmse
    return candidate_score > selected_score


def _selection_metric_improved(candidate, current, metric: str) -> bool:
    candidate = float(candidate)
    current = float(current)
    if not np.isfinite(candidate):
        return False
    if not np.isfinite(current):
        return True
    if metric in {"rmse", "mae"}:
        return candidate < current
    return candidate > current


def _selection_metric_improved_by_delta(candidate, current, metric: str, *, min_delta: float) -> bool:
    candidate = float(candidate)
    current = float(current)
    if not np.isfinite(candidate):
        return False
    if not np.isfinite(current):
        return True
    if metric in {"rmse", "mae"}:
        return candidate < current - float(min_delta)
    return candidate > current + float(min_delta)


def _selection_metric_within_tolerance(candidate, current, metric: str, *, tolerance: float) -> bool:
    candidate = float(candidate)
    current = float(current)
    if not np.isfinite(candidate) or not np.isfinite(current):
        return False
    if metric in {"rmse", "mae"}:
        return candidate <= current + float(tolerance)
    return candidate >= current - float(tolerance)


def _assert_resume_config_compatible(saved: dict, current: dict) -> None:
    saved_cmp = normalize_archived_settings(json.loads(json.dumps(saved)))
    current_cmp = json.loads(json.dumps(current))
    # Older runs serialized optional post-training output settings.
    saved_cmp.pop("post_evaluation", None)
    if "selection" in saved_cmp:
        saved_cmp["selection"].setdefault("scale_validation_amplitude", False)
    for key in (
        "episodes",
        "eval_interval",
        "checkpoint_interval",
        "verbose",
        "early_stopping_patience",
        "early_stopping_min_delta",
        "early_stopping_min_episodes",
        "validation_selection_min_episode",
        "best_snapshot_min_episode",
        "best_snapshot_score_tolerance",
        "keep_best_snapshot_tables",
        "keep_best_snapshot_figures",
        "keep_best_snapshot_models",
        "evaluate_test_during_training",
    ):
        saved_cmp.get("loop", {}).pop(key, None)
        current_cmp.get("loop", {}).pop(key, None)
    if saved_cmp != current_cmp:
        raise ValueError(
            "Current SAC config is not compatible with the checkpoint. "
            "Only loop.episodes, loop.eval_interval, loop.checkpoint_interval, loop.verbose, "
            "loop early-stopping settings, and loop best-snapshot settings may change when resuming."
        )
