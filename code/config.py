"""Central settings for the NFL offensive line analytics pipeline."""

from pathlib import Path

# Resolve paths from this file, not from the terminal's working directory.
PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATA_DIR = PROJECT_ROOT / "data" / "nfl-big-data-bowl-2027"
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "outputs" / "pipeline"

SEASONS = (2023, 2024, 2025)

REQUIRED_FILES = (
    "combine_results.csv",
    "combine_tracking.csv",
    *(f"game_tracking_{season}.csv" for season in SEASONS),
    "games.csv",
    "player_career_successes.csv",
    "player_play.csv",
    "players.csv",
)


def resolve_project_path(path: str | Path) -> Path:
    """Resolve absolute paths or paths relative to the project root."""
    path = Path(path).expanduser()
    return (PROJECT_ROOT / path).resolve()


# Original Audit 01, Cells 4–8. These are analytical settings, not targets.
OL_POSITIONS = ("C", "G", "T")
WAVE_DRILL = "FIVE_YARD_WAVE_DRILL_SLIDE_AND_SHUFFLE"
MIRROR_DRILL = "PASS_PRO_MIRROR_DRILL"
MIN_OPPORTUNITIES = 100
CHUNK_SIZE = 500_000
DEFAULT_REFERENCE_DIR = PROJECT_ROOT / "outputs" / "audit_reports"

# Historical checks only: never used to determine player eligibility.
COHORT_ANCHORS = {
    "all_ol_players": 121,
    "wave_players": 120,
    "mirror_players": 121,
    "both_drills_players": 120,
    "all_ol_eligible_opportunities": 48_536,
    "players_with_nfl_outcomes": 88,
    "players_with_100_opportunities": 66,
    "primary_players": 66,
    "primary_opportunities": 47_877,
    "primary_pressures": 4_024,
}


# Original NFL movement settings (Notebook 06, Cells 1–6); reproduce, not redefine.
PLAYER_PLAY_KEYS = ["game_id", "play_id", "nfl_id"]
DEFAULT_MOVEMENT_REFERENCE_DIR = PROJECT_ROOT / "outputs" / "exploration" / "nfl_movement"
NFL_WINDOWS = (1.0, 2.0)
NFL_EXPECTED_DT = 0.1
NFL_TIME_TOLERANCE = 1e-6
NFL_MIN_LATERAL_TRAVEL = 0.10
NFL_SNAP_EVENTS = ("ball_snap", "snap_direct")
NFL_END_EVENTS = ("pass_forward", "pass_shovel", "qb_sack", "qb_strip_sack")
NFL_PRESSURE_TIME_TOLERANCE = 0.1
MOVEMENT_PARITY_ATOL = 1e-8
MOVEMENT_PARITY_RTOL = 1e-9

# Historical NFL movement counts and archived opportunity-feature export.
OPPORTUNITY_ANCHORS = {
    "unfiltered_player_plays": 97_963,
    "regular_season": 85_106,
    "offensive_possession": 85_106,
    "ol_alignment": 84_475,
    "non_nullified": 80_867,
    "passpro_evaluated": 47_877,
    "eligible_players": 66,
    "distinct_plays": 36_440,
    "games": 688,
    "pressures": 4_024,
    "zero_rusher_opportunities": 2_148,
    "season_2023": 8_186,
    "season_2024": 15_857,
    "season_2025": 23_834,
}
TRACKING_ANCHORS = {
    2023: {"frames": 615_186, "tracked_opportunities": 8_186, "missing_opportunities": 0,
           "duplicate_timestamp_rows": 0, "valid_1s": 8_140, "pre_pressure_1s": 8_140,
           "valid_2s": 6_722, "pre_pressure_2s": 6_636},
    2024: {"frames": 1_198_145, "tracked_opportunities": 15_857, "missing_opportunities": 0,
           "duplicate_timestamp_rows": 0, "valid_1s": 15_769, "pre_pressure_1s": 15_767,
           "valid_2s": 13_120, "pre_pressure_2s": 12_998},
    2025: {"frames": 1_797_837, "tracked_opportunities": 23_834, "missing_opportunities": 0,
           "duplicate_timestamp_rows": 0, "valid_1s": 23_682, "pre_pressure_1s": 23_680,
           "valid_2s": 19_545, "pre_pressure_2s": 19_374},
}

WINDOW_ANCHORS = {
    "primary_1s_opportunities": 47_587,
    "primary_1s_pressures": 4_020,
    "primary_1s_players": 66,
    "primary_1s_games": 688,
    "secondary_2s_opportunities": 39_008,
    "secondary_2s_pressures": 3_581,
}


# N08 Cells 4–5 (joint movement) and Cell 7 (final player validation).
DEFAULT_EFFECTIVENESS_REFERENCE_DIR = PROJECT_ROOT / "outputs" / "exploration" / "nfl_movement_effectiveness"
DEPTH_FEATURE = "nfl_1s_depth_gain"
LATERAL_FEATURE = "nfl_1s_lateral_p90_abs_velocity"
ALTERNATIVE_LATERAL_FEATURE = "nfl_1s_lateral_travel"
JOINT_QUANTILES = 5
JOINT_MIN_FORMATION_OPPORTUNITIES = 100
JOINT_MIN_CELL_OPPORTUNITIES = 100
JOINT_MIN_CELL_PRESSURES = 10
JOINT_MIN_CELL_PLAYERS = 5
PROFILE_LEVELS = ("Low", "Middle", "High")

CONTEXT_FEATURES = ["lined_up_position", "season", "offense_formation"]
CONTEXT_FOLDS = 5
CONTEXT_LOGISTIC_C = 1.0
CONTEXT_MAX_ITER = 1000
EFFECTIVENESS_SEED = 42
EFFECTIVENESS_BOOTSTRAPS = 2000
EFFECTIVENESS_GAME_SPLITS = 20
MIN_SPLIT_OPPORTUNITIES = 40
MIN_SPLIT_GAMES = 3
MIN_SITUATIONAL_OPPORTUNITIES = 50
THRESHOLD_DEFINITIONS = {
    "Broad": (0.40, 0.60),
    "Primary": (1 / 3, 2 / 3),
    "Strict": (0.25, 0.75),
    "Extreme": (0.20, 0.80),
}
# Rounded historical anchors from N08 outputs; used only for reporting.
JOINT_EFFECTIVENESS_ANCHORS = {
    "low_depth_high_lateral_pct": 3.076,
    "high_depth_low_lateral_pct": 14.513,
    "joint_profile_spread_pp": 11.437,
}
PLAYER_EFFECTIVENESS_ANCHORS = {
    "mpb_poe_rho": -0.408,
    "bootstrap_ci_lower": -0.608,
    "bootstrap_ci_upper": -0.185,
    "median_cross_half_rho": -0.220,
    "median_mpb_repeatability": 0.782,
}
EFFECTIVENESS_PARITY_ATOL = 1e-7
EFFECTIVENESS_PARITY_RTOL = 1e-9


# Combine movement preparation (01_combine_movement_prep.ipynb, Cells 2–3).
COMBINE_DRILL_NAME_MAP = {
    "FIVE_YARD_WAVE_DRILL_SLIDE_AND_SHUFFLE": "wave",
    "PASS_RUSH_DROP": "pass_rush_drop",
    "PASS_PRO-MIRROR_DRILL": "mirror",
    "PASS_PRO_MIRROR_DRILL": "mirror",
}
COMBINE_DRILL_ORDER = ("wave", "pass_rush_drop", "mirror")
COMBINE_EXPECTED_DT = 0.1
COMBINE_DT_TOLERANCE = 0.001
COMBINE_RECORDING_KEY = ["draft_year", "nfl_id", "event_id", "drill_name", "attempt"]
DEFAULT_COMBINE_PREP_REFERENCE_DIR = PROJECT_ROOT / "outputs" / "processed" / "combine_movement"
DEFAULT_DROP_REFERENCE_DIR = PROJECT_ROOT / "outputs" / "exploration" / "pass_rush_drop"

# Historical notebook output counts; never used to select or alter observations.
COMBINE_PREP_ANCHORS = {
    "primary_players": 66,
    "cohort_tracking_frames": 43865,
    "selected_frames": 21736,
    "recordings": 261,
    "combine_results_matches": 66,
    "movement_columns": 46,
    "quality_columns": 28,
    "profile_columns": 20,
    "complete_recordings": 261,
    "duplicate_timestamp_excess": 0,
    "irregular_intervals": 0,
    "valid_motion_intervals": 21475,
    "valid_acceleration_intervals": 21214,
    "wave_players": 66,
    "wave_recordings": 66,
    "wave_frames": 10146,
    "pass_rush_drop_players": 65,
    "pass_rush_drop_recordings": 129,
    "pass_rush_drop_frames": 5791,
    "mirror_players": 66,
    "mirror_recordings": 66,
    "mirror_frames": 5799,
}


# Pass Rush Drop alignment and extraction (02_pass_rush_drop_features.ipynb, Cells 5–6).
DROP_ALIGNMENT_CONFIG = {'onset_thresholds': [0.5, 0.75, 1.0],
 'primary_onset_threshold': 0.75,
 'sustained_frames': 3,
 'depth_landmarks': [2.0, 4.0, 10.0],
 'feature_windows': [0.5, 1.0, 1.5, 2.0],
 'direction_threshold': 0.25,
 'extended_depth_threshold': 12.0,
 'finish_tolerance': 0.5}
DROP_FEATURE_CONFIG = {'windows_s': [0.5, 1.0, 1.5, 2.0],
 'onset_thresholds': [0.5, 0.75, 1.0],
 'primary_onset_threshold': 0.75,
 'onset_sensitivity_flag_s': 0.5,
 'depth_segments': [(2, 4), (4, 10)],
 'primary_windows_s': [1.0, 2.0]}
DROP_PRIMARY_FEATURES = ['onset_1p0s_depth_gain',
 'onset_2p0s_lateral_travel',
 'segment_2to4yd_duration_s',
 'time_to_4yd_onset_s']
DROP_SECONDARY_FEATURES = ['segment_2to4yd_mean_speed_change_rate', 'segment_4to10yd_mean_depth_velocity']
DROP_ALTERNATIVE_FEATURES = ['onset_1p0s_lateral_travel',
 'onset_1p0s_mean_speed',
 'onset_2p0s_depth_gain',
 'time_to_2yd_onset_s']
DROP_FINAL_CANDIDATES = DROP_PRIMARY_FEATURES + DROP_SECONDARY_FEATURES + DROP_ALTERNATIVE_FEATURES
DROP_DIRECTION_COLUMNS = ["direction_at_2yd", "direction_at_4yd", "endpoint_direction"]
DROP_DIRECTION_METHODS = [*DROP_DIRECTION_COLUMNS, "direction_consensus"]
DROP_DIRECTION_LABELS = ["y_negative", "y_positive"]
DROP_PLAYER_KEYS = ["nfl_id", "display_name", "draft_year", "nfl_position"]
# Historical anchors from final archived recording/player exports, not filters.
DROP_ANCHORS = {
    "players": 65, "recordings": 129, "frames": 5791,
    "recording_feature_columns": 223, "candidate_features": 10,
    "reviewed_recordings": 10, "onset_sensitive_recordings": 9,
    "inspection_sensitive_recordings": 7, "sensitivity_flagged_recordings": 12,
    "sensitivity_recordings": 117, "sensitivity_players_with_recordings": 65,
    "directional_rows": 1040, "late_segment_primary_players": 62,
    "late_segment_sensitivity_players": 58,
}


# Five-Yard Wave (03_five_yard_wave_features.ipynb, Cells 2–6).
DEFAULT_WAVE_REFERENCE_DIR = PROJECT_ROOT / "outputs" / "exploration" / "5yard_wave"
WAVE_CONFIG = {'official_start_x': 45.0,
 'official_start_y': 27.0,
 'official_end_x': 30.0,
 'onset_thresholds': [0.5, 0.75, 1.0],
 'sustained_frames': 3,
 'smoothing_frames': 5,
 'expected_dt': 0.1,
 'terminal_window_s': 2.0}
WAVE_SEGMENT_CONFIG = {'sprint_thresholds': [2.5, 3.0, 3.5],
 'primary_sprint_threshold': 3.0,
 'sprint_sustained_frames': 5,
 'sprint_backtrack_threshold': 0.5,
 'axis_velocity_threshold': 0.75,
 'axis_sustained_frames': 3,
 'max_reversal_gap_s': 1.5,
 'expected_dt': 0.1}
WAVE_FEATURE_CONFIG = {'initial_windows_s': [0.5, 1.0, 2.0],
 'onset_thresholds': [0.5, 0.75, 1.0],
 'sprint_landmarks_x': [40.0, 35.0, 30.0],
 'expected_dt': 0.1,
 'minimum_consistency_events': 3}
WAVE_VALIDATION_CONFIG = {'redundancy_threshold': 0.8,
 'sensitivity_target': 0.8,
 'minimum_coverage_pct': 90,
 'minimum_event_support': 2,
 'axis_thresholds': [0.5, 0.75, 1.0],
 'smoothing_windows': [3, 5, 7],
 'sprint_backtrack_thresholds': [0.25, 0.5, 1.0]}
WAVE_CANDIDATE_FAMILIES = {'Initial movement': ['recording_1p0s_path_distance',
                      'recording_1p0s_speed_gain',
                      'recording_2p0s_mean_speed',
                      'onset_0p5s_speed_gain',
                      'onset_1p0s_path_distance',
                      'onset_1p0s_mean_speed',
                      'onset_1p0s_speed_gain'],
 'Multidirectional mobility': ['multi_lateral_p90_abs_velocity',
                               'multi_longitudinal_p90_abs_velocity',
                               'multi_lateral_travel_rate',
                               'multi_longitudinal_travel_rate'],
 'Braking': ['lateral_braking_rate_median',
             'longitudinal_braking_rate_median',
             'lateral_braking_duration_s_median',
             'longitudinal_braking_duration_s_median'],
 'Redirection': ['lateral_threshold_transition_s_median',
                 'longitudinal_threshold_transition_s_median',
                 'lateral_peak_to_peak_duration_s_median',
                 'longitudinal_peak_to_peak_duration_s_median'],
 'Reacceleration': ['lateral_reacceleration_rate_median',
                    'longitudinal_reacceleration_rate_median',
                    'lateral_reacceleration_duration_s_median',
                    'longitudinal_reacceleration_duration_s_median',
                    'lateral_velocity_recovery_ratio_median',
                    'longitudinal_velocity_recovery_ratio_median'],
 'Sprint transition': ['sprint_start_1p0s_speed_gain',
                       'sprint_start_2p0s_speed_gain',
                       'sprint_start_1p0s_path_distance',
                       'sprint_x40_speed',
                       'sprint_x40_to_x35_speed_change_rate',
                       'sprint_x40_to_x30_mean_depth_velocity',
                       'sprint_x30_speed'],
 'Frequency and consistency': ['axis_reversals_per_second',
                               'lateral_reacceleration_rate_iqr',
                               'longitudinal_reacceleration_rate_iqr',
                               'lateral_braking_rate_iqr',
                               'longitudinal_braking_rate_iqr']}
WAVE_CANDIDATE_FEATURES = [feature for features in WAVE_CANDIDATE_FAMILIES.values() for feature in features]
WAVE_SELECTED_FEATURES = ['recording_1p0s_path_distance',
 'multi_lateral_p90_abs_velocity',
 'lateral_braking_rate_median',
 'lateral_peak_to_peak_duration_s_median',
 'lateral_reacceleration_rate_median',
 'lateral_velocity_recovery_ratio_median',
 'longitudinal_reacceleration_rate_median',
 'sprint_start_1p0s_speed_gain',
 'multi_longitudinal_p90_abs_velocity',
 'longitudinal_braking_rate_median',
 'axis_reversals_per_second',
 'sprint_x40_to_x30_mean_depth_velocity']
WAVE_PLAYER_KEYS = ["nfl_id", "display_name", "draft_year", "nfl_position"]
WAVE_REVERSAL_SCENARIOS = {'baseline': (0.75, 5),
 'lower_velocity_threshold': (0.5, 5),
 'higher_velocity_threshold': (1.0, 5),
 'less_smoothing': (0.75, 3),
 'more_smoothing': (0.75, 7)}
# Historical parity anchors only.
WAVE_ANCHORS = {
    "players": 66, "recordings": 66, "frames": 10146,
    "valid_segmentations": 66, "recording_feature_columns": 225,
    "candidate_features": 37, "selected_features": 12,
    "axis_runs": 547, "reversal_events": 317,
    "lateral_reversal_events": 195, "longitudinal_reversal_events": 122,
    "onset_sensitive_players": 20, "lateral_low_event_support_players": 2,
    "longitudinal_low_event_support_players": 25, "sprint_boundary_sensitive_players": 5,
    "longitudinal_braking_valid_players": 65, "longitudinal_reacceleration_valid_players": 65,
    "reversal_sensitivity_rows": 64, "onset_sensitivity_rows": 18,
    "sprint_sensitivity_rows": 8, "sprint_scenario_rows": 198,
}


# PassPro Mirror (04_pass_pro_mirror_features.ipynb, Cells 2–5).
DEFAULT_MIRROR_REFERENCE_DIR = PROJECT_ROOT / "outputs" / "exploration" / "passpro_mirror"
MIRROR_CONFIG = {'official_start_x': 45.0,
 'official_start_y': 26.0,
 'official_finish_x': 50.0,
 'expected_dt': 0.1,
 'smoothing_frames': 5,
 'onset_thresholds': [0.5, 0.75, 1.0],
 'onset_sustained_frames': 3,
 'terminal_velocity_thresholds': [1.5, 2.0, 2.5],
 'terminal_sustained_frames': 4,
 'terminal_backtrack_threshold': 0.5,
 'primary_terminal_threshold': 2.0}
MIRROR_FEATURE_CONFIG = {'axis_velocity_threshold': 0.75,
 'axis_sustained_frames': 3,
 'max_reversal_gap_s': 1.5,
 'expected_dt': 0.1,
 'minimum_consistency_events': 3,
 'minimum_direction_runs': 2,
 'initial_windows_s': [0.5, 1.0, 2.0]}
MIRROR_CANDIDATE_FAMILIES = {'Initial movement': ['recording_1p0s_path_distance',
                      'recording_1p0s_speed_gain',
                      'onset_0p5s_speed_gain',
                      'onset_1p0s_path_distance',
                      'onset_1p0s_speed_gain'],
 'Lateral mobility': ['mirror_lateral_mean_abs_velocity',
                      'mirror_lateral_p90_abs_velocity',
                      'mirror_lateral_peak_abs_velocity',
                      'mirror_lateral_travel_rate'],
 'Longitudinal control': ['mirror_longitudinal_range',
                          'mirror_longitudinal_std',
                          'mirror_longitudinal_mean_abs_velocity',
                          'mirror_longitudinal_mean_abs_start_offset',
                          'mirror_longitudinal_to_lateral_travel_ratio'],
 'Braking': ['lateral_braking_rate_median', 'lateral_braking_duration_s_median'],
 'Redirection': ['lateral_threshold_transition_s_median', 'lateral_peak_to_peak_duration_s_median'],
 'Reacceleration': ['lateral_reacceleration_rate_median',
                    'lateral_reacceleration_duration_s_median',
                    'lateral_velocity_recovery_ratio_median'],
 'Directional balance': ['directional_peak_velocity_imbalance',
                         'directional_reacceleration_imbalance'],
 'Frequency and consistency': ['lateral_reversals_per_second',
                               'lateral_braking_rate_iqr',
                               'lateral_reacceleration_rate_iqr'],
 'Terminal transition': ['terminal_0p5s_speed_gain',
                         'terminal_1p0s_speed_gain',
                         'terminal_1p0s_path_distance']}
MIRROR_VALIDATION_CONFIG = {'minimum_coverage_pct': 90,
 'sensitivity_target': 0.8,
 'redundancy_threshold': 0.8,
 'minimum_event_support': 3}
MIRROR_SCENARIOS = {'baseline': {},
 'lower_velocity_threshold': {'threshold': 0.5},
 'higher_velocity_threshold': {'threshold': 1.0},
 'less_smoothing': {'smoothing': 3},
 'more_smoothing': {'smoothing': 7},
 'earlier_onset': {'onset_col': 'onset_0p50_s'},
 'later_onset': {'onset_col': 'onset_1p00_s'},
 'earlier_terminal': {'terminal_col': 'terminal_backtrack_0p25_s'},
 'later_terminal': {'terminal_col': 'terminal_backtrack_1p00_s'}}
MIRROR_SELECTED_LIBRARY = [{'feature': 'onset_1p0s_path_distance',
  'movement_domain': 'Initial movement',
  'priority': 'primary',
  'unit': 'yards',
  'definition': 'Coordinate path distance during the first second following detected movement '
                'onset.',
  'selection_reason': 'High coverage, strong onset sensitivity and low draft-class association.',
  'limitation': 'Not a direct measure of reaction time or isolated acceleration.'},
 {'feature': 'mirror_lateral_p90_abs_velocity',
  'movement_domain': 'Lateral mobility',
  'priority': 'primary',
  'unit': 'yards/second',
  'definition': '90th percentile of absolute coordinate-derived lateral velocity during the mirror '
                'phase.',
  'selection_reason': 'Strong boundary stability and low draft-class association.',
  'limitation': 'Observed velocity depends on movement distance and coach instructions.'},
 {'feature': 'mirror_longitudinal_std',
  'movement_domain': 'Longitudinal control',
  'priority': 'primary',
  'unit': 'yards',
  'definition': 'Sample standard deviation of longitudinal position during lateral mirroring.',
  'selection_reason': 'Strong stability, negligible draft-class association and limited '
                      'correlation with lateral mobility.',
  'limitation': 'Lower variability is not automatically evidence of superior blocking technique.'},
 {'feature': 'mirror_longitudinal_to_lateral_travel_ratio',
  'movement_domain': 'Relative movement control',
  'priority': 'primary',
  'unit': 'ratio',
  'definition': 'Total absolute longitudinal travel divided by total absolute lateral travel.',
  'selection_reason': 'Complements absolute longitudinal variability by accounting for lateral '
                      'movement volume.',
  'limitation': 'Depends on both longitudinal movement and the lateral travel denominator.'},
 {'feature': 'lateral_peak_to_peak_duration_s_median',
  'movement_domain': 'Lateral redirection',
  'priority': 'primary',
  'unit': 'seconds',
  'definition': 'Median elapsed time between peak lateral velocities in consecutive '
                'opposite-direction runs.',
  'selection_reason': 'Strongest reversal timing stability among candidate event measurements.',
  'limitation': 'Includes braking and reacceleration and depends on movement speed and distance.'},
 {'feature': 'lateral_reacceleration_rate_median',
  'movement_domain': 'Lateral reacceleration',
  'priority': 'primary',
  'unit': 'yards/second^2',
  'definition': 'Median lateral velocity magnitude gained from reversal minimum to subsequent peak '
                'divided by elapsed time.',
  'selection_reason': 'Football relevance, full coverage and comparability with Five-Yard Wave.',
  'limitation': 'Borderline within-class detection sensitivity; retain provisionally and test '
                'alternatives.'},
 {'feature': 'lateral_braking_rate_median',
  'movement_domain': 'Lateral braking',
  'priority': 'secondary',
  'unit': 'yards/second^2',
  'definition': 'Median lateral velocity magnitude lost from preceding peak to reversal minimum '
                'divided by elapsed time.',
  'selection_reason': 'Football relevance and cross-drill comparability.',
  'limitation': 'Moderate detection-setting sensitivity.'},
 {'feature': 'lateral_velocity_recovery_ratio_median',
  'movement_domain': 'Relative velocity recovery',
  'priority': 'secondary',
  'unit': 'ratio',
  'definition': 'Median subsequent peak lateral velocity divided by preceding peak lateral '
                'velocity.',
  'selection_reason': 'Captures relative velocity recovery rather than absolute movement velocity.',
  'limitation': 'Depends on movement demands and has borderline within-class sensitivity.'},
 {'feature': 'lateral_reversals_per_second',
  'movement_domain': 'Movement frequency',
  'priority': 'secondary',
  'unit': 'reversals/second',
  'definition': 'Detected lateral reversal count divided by estimated mirror-phase duration.',
  'selection_reason': 'Strong event-count stability and complete player coverage.',
  'limitation': 'Coach cadence and movement distance influence reversal frequency.'},
 {'feature': 'terminal_0p5s_speed_gain',
  'movement_domain': 'Terminal transition',
  'priority': 'secondary',
  'unit': 'yards/second',
  'definition': 'Change in recorded speed during the first half-second of estimated terminal '
                'movement.',
  'selection_reason': 'Complete coverage and strong boundary stability.',
  'limitation': 'Terminal movement is not the primary lateral mirroring task.'}]
MIRROR_CANDIDATE_FEATURES = [feature for features in MIRROR_CANDIDATE_FAMILIES.values() for feature in features]
MIRROR_SELECTED_FEATURES = [item["feature"] for item in MIRROR_SELECTED_LIBRARY]
# Historical parity anchors; not used as feature filters.
MIRROR_ANCHORS = {
    "players": 66, "recordings": 66, "frames": 5799,
    "valid_segmentations": 66, "recording_feature_columns": 145,
    "candidate_features": 29, "selected_features": 10,
    "lateral_runs": 348, "reversal_events": 280,
    "onset_sensitive_players": 1, "terminal_sensitive_players": 0,
    "low_event_support_players": 1, "finish_not_reached_players": 9,
    "long_recording_players": 1, "invalid_segmentation_players": 0,
    "low_motion_coverage_players": 0, "complete_selected_players": 66,
    "sensitivity_scenarios": 9, "sensitivity_rows": 240, "onset_sensitivity_rows": 6,
    "selected_scenario_rows": 594,
}


# Integrated Combine movement profiles (original feature integration definitions).
DEFAULT_INTEGRATION_REFERENCE_DIR = PROJECT_ROOT / "outputs" / "exploration" / "combine_movement_integration"

INTEGRATION_DRILL_SOURCES = {'drop': {'drill': 'Pass Rush Drop', 'directory': 'pass_rush_drop', 'file_prefix': 'pass_rush_drop'},
 'wave': {'drill': 'Five-Yard Wave', 'directory': '5yard_wave', 'file_prefix': 'five_yard_wave'},
 'mirror': {'drill': 'PassPro Mirror', 'directory': 'passpro_mirror', 'file_prefix': 'passpro_mirror'}}

COMBINE_METADATA_COLS = ['nfl_id', 'display_name', 'draft_year', 'nfl_position']

INTEGRATION_CONFIG = {'minimum_pairwise_players': 40,
 'strong_correlation_threshold': 0.7,
 'redundancy_threshold': 0.85,
 'class_sensitivity_threshold': 0.2}

TARGETED_COMPARISONS = [('Initial movement', 'wave_recording_1p0s_path_distance', 'mirror_onset_1p0s_path_distance'),
 ('Lateral mobility', 'wave_multi_lateral_p90_abs_velocity', 'mirror_lateral_p90_abs_velocity'),
 ('Lateral braking', 'wave_lateral_braking_rate_median', 'mirror_lateral_braking_rate_median'),
 ('Lateral redirection',
  'wave_lateral_peak_to_peak_duration_s_median',
  'mirror_lateral_peak_to_peak_duration_s_median'),
 ('Lateral reacceleration',
  'wave_lateral_reacceleration_rate_median',
  'mirror_lateral_reacceleration_rate_median'),
 ('Relative velocity recovery',
  'wave_lateral_velocity_recovery_ratio_median',
  'mirror_lateral_velocity_recovery_ratio_median'),
 ('Movement frequency', 'wave_axis_reversals_per_second', 'mirror_lateral_reversals_per_second'),
 ('Terminal transition', 'wave_sprint_start_1p0s_speed_gain', 'mirror_terminal_0p5s_speed_gain'),
 ('Drop depth vs initial mirror movement', 'drop_onset_1p0s_depth_gain', 'mirror_onset_1p0s_path_distance'),
 ('Drop depth vs initial wave movement', 'drop_onset_1p0s_depth_gain', 'wave_recording_1p0s_path_distance'),
 ('Drop lateral travel vs mirror mobility',
  'drop_onset_2p0s_lateral_travel',
  'mirror_lateral_p90_abs_velocity'),
 ('Drop lateral travel vs wave mobility',
  'drop_onset_2p0s_lateral_travel',
  'wave_multi_lateral_p90_abs_velocity'),
 ('Mirror mobility vs longitudinal control', 'mirror_lateral_p90_abs_velocity', 'mirror_longitudinal_std'),
 ('Mirror mobility vs relative movement control',
  'mirror_lateral_p90_abs_velocity',
  'mirror_longitudinal_to_lateral_travel_ratio')]

INTEGRATION_FEATURE_GROUPS = {'Pass Rush Drop': ['drop_onset_1p0s_depth_gain',
                    'drop_onset_2p0s_lateral_travel',
                    'drop_segment_2to4yd_duration_s',
                    'drop_time_to_4yd_onset_s',
                    'drop_segment_2to4yd_mean_speed_change_rate',
                    'drop_segment_4to10yd_mean_depth_velocity',
                    'drop_onset_1p0s_lateral_travel',
                    'drop_onset_1p0s_mean_speed',
                    'drop_onset_2p0s_depth_gain',
                    'drop_time_to_2yd_onset_s'],
 'Five-Yard Wave': ['wave_recording_1p0s_path_distance',
                    'wave_multi_lateral_p90_abs_velocity',
                    'wave_lateral_braking_rate_median',
                    'wave_lateral_peak_to_peak_duration_s_median',
                    'wave_lateral_reacceleration_rate_median',
                    'wave_lateral_velocity_recovery_ratio_median',
                    'wave_longitudinal_reacceleration_rate_median',
                    'wave_sprint_start_1p0s_speed_gain',
                    'wave_multi_longitudinal_p90_abs_velocity',
                    'wave_longitudinal_braking_rate_median',
                    'wave_axis_reversals_per_second',
                    'wave_sprint_x40_to_x30_mean_depth_velocity'],
 'PassPro Mirror': ['mirror_onset_1p0s_path_distance',
                    'mirror_lateral_p90_abs_velocity',
                    'mirror_longitudinal_std',
                    'mirror_longitudinal_to_lateral_travel_ratio',
                    'mirror_lateral_peak_to_peak_duration_s_median',
                    'mirror_lateral_reacceleration_rate_median',
                    'mirror_lateral_braking_rate_median',
                    'mirror_lateral_velocity_recovery_ratio_median',
                    'mirror_lateral_reversals_per_second',
                    'mirror_terminal_0p5s_speed_gain']}

INTEGRATION_MOVEMENT_MAPPING = {'Initial depth acquisition': {'features': ['drop_onset_1p0s_depth_gain',
                                            'drop_time_to_2yd_onset_s',
                                            'drop_time_to_4yd_onset_s',
                                            'drop_onset_2p0s_depth_gain'],
                               'nfl_candidate': 'Snap-relative retreat depth at fixed time windows',
                               'feasibility': 'High'},
 'Initial movement': {'features': ['drop_onset_1p0s_mean_speed',
                                   'wave_recording_1p0s_path_distance',
                                   'mirror_onset_1p0s_path_distance'],
                      'nfl_candidate': 'Early post-snap path distance and mean speed',
                      'feasibility': 'High'},
 'Early lateral movement': {'features': ['drop_onset_1p0s_lateral_travel', 'drop_onset_2p0s_lateral_travel'],
                            'nfl_candidate': 'Lateral travel during initial pass set',
                            'feasibility': 'High'},
 'Depth progression': {'features': ['drop_segment_2to4yd_duration_s',
                                    'drop_segment_2to4yd_mean_speed_change_rate',
                                    'drop_segment_4to10yd_mean_depth_velocity'],
                       'nfl_candidate': 'Retreat velocity and depth progression',
                       'feasibility': 'Moderate'},
 'Lateral mobility': {'features': ['wave_multi_lateral_p90_abs_velocity', 'mirror_lateral_p90_abs_velocity'],
                      'nfl_candidate': 'Upper-percentile absolute lateral velocity',
                      'feasibility': 'High'},
 'Longitudinal mobility': {'features': ['wave_multi_longitudinal_p90_abs_velocity'],
                           'nfl_candidate': 'Upper-percentile absolute longitudinal velocity',
                           'feasibility': 'High'},
 'Longitudinal control': {'features': ['mirror_longitudinal_std',
                                       'mirror_longitudinal_to_lateral_travel_ratio'],
                          'nfl_candidate': 'Depth variability and relative axis travel',
                          'feasibility': 'Moderate'},
 'Braking': {'features': ['wave_lateral_braking_rate_median',
                          'wave_longitudinal_braking_rate_median',
                          'mirror_lateral_braking_rate_median'],
             'nfl_candidate': 'Axis-specific deceleration during movement changes',
             'feasibility': 'Moderate'},
 'Directional redirection': {'features': ['wave_lateral_peak_to_peak_duration_s_median',
                                          'mirror_lateral_peak_to_peak_duration_s_median'],
                             'nfl_candidate': 'Duration of complete lateral reversal events',
                             'feasibility': 'Uncertain'},
 'Reacceleration': {'features': ['wave_lateral_reacceleration_rate_median',
                                 'wave_longitudinal_reacceleration_rate_median',
                                 'mirror_lateral_reacceleration_rate_median'],
                    'nfl_candidate': 'Axis-specific acceleration after redirection',
                    'feasibility': 'Moderate'},
 'Relative velocity recovery': {'features': ['wave_lateral_velocity_recovery_ratio_median',
                                             'mirror_lateral_velocity_recovery_ratio_median'],
                                'nfl_candidate': 'Post-reversal to pre-reversal velocity ratio',
                                'feasibility': 'Uncertain'},
 'Movement frequency': {'features': ['wave_axis_reversals_per_second', 'mirror_lateral_reversals_per_second'],
                        'nfl_candidate': 'Directional reversal frequency and event support',
                        'feasibility': 'Moderate'},
 'Terminal transition': {'features': ['wave_sprint_start_1p0s_speed_gain',
                                      'wave_sprint_x40_to_x30_mean_depth_velocity',
                                      'mirror_terminal_0p5s_speed_gain'],
                         'nfl_candidate': 'Acceleration following controlled movement',
                         'feasibility': 'Uncertain'}}

INTEGRATION_DRILL_LIMITATIONS = {'drop': 'Different starting stances and observed directions; pooled measurements are task-dependent and do '
         'not establish directional symmetry.',
 'wave': 'Draft-class differences in movement demands; recording-relative onset and sprint segmentation '
         'limitations; coach stimulus timing unavailable.',
 'mirror': 'Reversal mechanics depend on movement demand and event support; finish and terminal transition '
           'quality flags must be retained.'}

INTEGRATION_INITIAL_SHORTLIST = ['drop_onset_1p0s_depth_gain',
 'drop_onset_2p0s_lateral_travel',
 'mirror_onset_1p0s_path_distance',
 'mirror_lateral_p90_abs_velocity',
 'mirror_longitudinal_std',
 'mirror_longitudinal_to_lateral_travel_ratio',
 'mirror_lateral_reacceleration_rate_median',
 'wave_lateral_reacceleration_rate_median']

INTEGRATION_CLASS_REVIEW_THRESHOLD = 0.15
INTEGRATION_MIN_CLASS_PAIR_PLAYERS = 10
# Original observed results are verification anchors, never feature inputs.
INTEGRATION_ANCHORS = {
    "players": 66, "profile_columns": 80, "features": 32, "dictionary_rows": 32,
    "drop_features": 10, "wave_features": 12, "mirror_features": 10,
    "all_three_drills": 65, "complete_all_features": 61, "complete_shortlist": 65,
    "shortlist_features": 8, "class_review_features": 9,
    "drop_class_review": 2, "wave_class_review": 7, "mirror_class_review": 0,
    "feature_pairs": 496, "cross_drill_pairs": 340, "within_drill_pairs": 156,
    "cross_drill_pairs_with_estimates": 340, "cross_drill_strong_pairs": 0,
    "cross_drill_redundant_pairs": 0, "cross_drill_class_sensitive_pairs": 22,
    "targeted_pairs": 14,
}


# NFL lateral reversal, split-half reliability and player profile definitions.

NFL_REVERSAL_CONFIG = {'window_s': 2.0,
 'expected_dt': 0.1,
 'smoothing_frames': 5,
 'primary_threshold': 0.75,
 'velocity_thresholds': [0.5, 0.75, 1.0],
 'minimum_run_frames': 3,
 'maximum_transition_gap_s': 1.5}

NFL_RELIABILITY_CONFIG = {'minimum_base_opportunities_per_half': 20,
 'minimum_reversal_events_per_half': 5,
 'minimum_threshold_events': 10,
 'minimum_players_for_correlation': 10}

NFL_BASE_CANDIDATES = ['nfl_1s_depth_gain',
 'nfl_1s_path_distance',
 'nfl_1s_lateral_travel',
 'nfl_1s_lateral_p90_abs_velocity',
 'nfl_2s_depth_gain',
 'nfl_2s_lateral_travel',
 'nfl_2s_lateral_p90_abs_velocity',
 'nfl_2s_longitudinal_std',
 'nfl_2s_longitudinal_to_lateral_travel_ratio']

NFL_REVERSAL_CANDIDATES = ['braking_duration_s',
 'braking_rate',
 'peak_to_peak_duration_s',
 'reacceleration_duration_s',
 'reacceleration_rate',
 'velocity_recovery_ratio']

NFL_PROFILE_FEATURE_DEFINITIONS = [('nfl_1s_depth_gain', 'Initial depth acquisition', 'primary', 'yards', '1s'),
 ('nfl_1s_path_distance', 'Initial movement', 'primary', 'yards', '1s'),
 ('nfl_1s_lateral_travel', 'Early lateral movement', 'primary', 'yards', '1s'),
 ('nfl_1s_lateral_p90_abs_velocity', 'Lateral mobility', 'primary', 'yards/second', '1s'),
 ('nfl_2s_longitudinal_std', 'Longitudinal variability', 'primary', 'yards', '2s'),
 ('nfl_2s_longitudinal_to_lateral_travel_ratio', 'Relative axis travel', 'primary', 'ratio', '2s'),
 ('nfl_2s_depth_gain', 'Depth acquisition', 'secondary', 'yards', '2s'),
 ('nfl_2s_lateral_travel', 'Lateral movement', 'secondary', 'yards', '2s'),
 ('nfl_2s_lateral_p90_abs_velocity', 'Lateral mobility', 'secondary', 'yards/second', '2s'),
 ('braking_rate', 'Lateral braking', 'exploratory', 'yards/second^2', 'reversal'),
 ('velocity_recovery_ratio', 'Relative velocity recovery', 'exploratory', 'ratio', 'reversal'),
 ('reacceleration_rate', 'Lateral reacceleration', 'exploratory', 'yards/second^2', 'reversal')]

NFL_TRANSLATION_MAPPING = [('drop_onset_1p0s_depth_gain', 'nfl_1s_depth_gain', 'primary', 'Early depth acquisition'),
 ('drop_onset_2p0s_lateral_travel', 'nfl_2s_lateral_travel', 'secondary', 'Matched-duration lateral travel'),
 ('drop_onset_2p0s_lateral_travel', 'nfl_1s_lateral_travel', 'secondary', 'Earlier-window sensitivity'),
 ('mirror_onset_1p0s_path_distance', 'nfl_1s_path_distance', 'primary', 'Initial movement distance'),
 ('mirror_lateral_p90_abs_velocity', 'nfl_1s_lateral_p90_abs_velocity', 'primary', 'Early lateral mobility'),
 ('mirror_longitudinal_std', 'nfl_2s_longitudinal_std', 'primary', 'Longitudinal movement variability'),
 ('mirror_longitudinal_to_lateral_travel_ratio',
  'nfl_2s_longitudinal_to_lateral_travel_ratio',
  'primary',
  'Relative axis travel'),
 ('wave_lateral_reacceleration_rate_median',
  'nfl_reversal_reacceleration_rate',
  'exploratory',
  'Conditional lateral reacceleration'),
 ('mirror_lateral_reacceleration_rate_median',
  'nfl_reversal_reacceleration_rate',
  'exploratory',
  'Conditional lateral reacceleration')]

NFL_PROFILE_MIN_BASE = 40
NFL_PROFILE_MIN_REVERSAL = 10
NFL_PROFILE_ANCHORS = {
    "players": 66, "base_opportunities": 47877, "valid_2s_opportunities": 39387,
    "events_all_thresholds": 15003, "events_threshold_0.5": 8902,
    "events_threshold_0.75": 4524, "events_threshold_1.0": 1577,
    "pre_pressure_events": 4427, "players_1_event": 66, "players_5_events": 65,
    "players_10_events": 62, "players_20_events": 52, "players_50_events": 27,
    "feature_dictionary_rows": 12, "reliability_rows": 45, "threshold_sensitivity_rows": 12,
    "profile_columns": 32, "movement_mappings": 9,
}


# Original pre-specified player-level movement translation methods.
DEFAULT_TRANSLATION_REFERENCE_DIR = PROJECT_ROOT / "outputs" / "exploration" / "combine_to_nfl_movement"

CORRELATION_CONFIG = {'bootstrap_iterations': 5000, 'confidence_level': 0.95, 'minimum_reversal_events': 10, 'random_state': 42}

ADJUSTMENT_CONFIG = {'bootstrap_iterations': 2000, 'minimum_subgroup_players': 10, 'random_state': 42}

SITUATIONAL_CONFIG = {'minimum_opportunities': 30,
 'minimum_players': 15,
 'upper_quantile': 0.9,
 'bootstrap_iterations': 2000,
 'random_seed': 42}

SITUATIONAL_RELATIONSHIPS = [{'relationship_id': 1,
  'domain': 'Early depth acquisition',
  'priority': 'primary',
  'combine_feature': 'drop_onset_1p0s_depth_gain',
  'nfl_feature': 'nfl_1s_depth_gain',
  'window': '1s'},
 {'relationship_id': 2,
  'domain': 'Initial movement distance',
  'priority': 'primary',
  'combine_feature': 'mirror_onset_1p0s_path_distance',
  'nfl_feature': 'nfl_1s_path_distance',
  'window': '1s'},
 {'relationship_id': 3,
  'domain': 'Early lateral mobility',
  'priority': 'primary',
  'combine_feature': 'mirror_lateral_p90_abs_velocity',
  'nfl_feature': 'nfl_1s_lateral_p90_abs_velocity',
  'window': '1s'},
 {'relationship_id': 4,
  'domain': 'Longitudinal movement variability',
  'priority': 'primary',
  'combine_feature': 'mirror_longitudinal_std',
  'nfl_feature': 'nfl_2s_longitudinal_std',
  'window': '2s'},
 {'relationship_id': 5,
  'domain': 'Relative axis travel',
  'priority': 'primary',
  'combine_feature': 'mirror_longitudinal_to_lateral_travel_ratio',
  'nfl_feature': 'nfl_2s_longitudinal_to_lateral_travel_ratio',
  'window': '2s'},
 {'relationship_id': 6,
  'domain': 'Matched-duration lateral travel',
  'priority': 'secondary',
  'combine_feature': 'drop_onset_2p0s_lateral_travel',
  'nfl_feature': 'nfl_2s_lateral_travel',
  'window': '2s'},
 {'relationship_id': 7,
  'domain': 'Earlier-window lateral travel',
  'priority': 'secondary',
  'combine_feature': 'drop_onset_2p0s_lateral_travel',
  'nfl_feature': 'nfl_1s_lateral_travel',
  'window': '1s'}]

TRANSLATION_COUNT_ANCHORS = {
    "players":66,"linked_columns":112,"relationships":9,"primary_relationships":5,
    "secondary_relationships":2,"exploratory_relationships":2,"position_comparisons":18,
    "primary_unadjusted_ci_excluding_zero":0,"primary_adjusted_ci_excluding_zero":0,
    "primary_holm_significant":0,"situational_populations":4,"situational_comparisons":28,
    "situational_player_profiles":1435,"matched_context_comparisons":14,
    "paired_p90_difference_ci_excluding_zero":0,
}
TRANSLATION_ROUNDED_ANCHORS = {
    "early_depth_unadjusted":0.196,"early_depth_adjusted":0.205,
    "shotgun_iol_initial_movement":-0.237,"shotgun_t_initial_movement":0.340,
    "all_mean_absolute_median_rho":0.102,"shotgun_mean_absolute_median_rho":0.092,
    "wave_reacceleration_adjusted":0.175,"mirror_reacceleration_adjusted":0.146,
    "nfl_reacceleration_split_half":0.358,
}

# Direct Combine-to-NFL effectiveness associations (original notebooks 08 Cell 6 and 09).
DEFAULT_DIRECT_EFFECTIVENESS_REFERENCE_DIR = PROJECT_ROOT / "outputs" / "exploration" / "combine_to_nfl_effectiveness"
DIRECT_TARGET_CONFIG = {
    "context_columns": ["lined_up_position", "formation_model", "season"],
    "context_folds": 5, "logistic_c": 1.0, "max_iter": 1000,
    "lower_quantile": 1 / 3, "upper_quantile": 2 / 3,
    "minimum_player_opportunities": 100,
    "reference_mpb_poe_rho": -0.4164,
}
DIRECT_READINESS_CONFIG = {
    "minimum_overall_coverage": 0.80, "minimum_group_players": 15,
    "minimum_group_coverage": 0.75, "minimum_unique_values": 5,
    "primary_nfl_source": "Notebook 08 Cell 6", "reference_mpb_poe_rho": -0.4164,
}
DIRECT_ASSOCIATION_CONFIG = {
    "minimum_players": 15, "fdr_alpha": 0.05, "exploratory_rho_threshold": 0.25,
    "primary_controls": ["draft_year", "nfl_position"],
    "alignment_controls": ["draft_year", "nfl_alignment_group"],
}
DIRECT_ROBUSTNESS_CONFIG = {
    "random_seed": 42, "bootstrap_iterations": 2000, "confidence_level": 0.95,
    "minimum_players": 12, "minimum_valid_bootstrap_pct": 90,
    "minimum_exploratory_rho": 0.25,
}
DIRECT_PRIMARY_TARGETS = ["movement_profile_balance_pp", "pressure_over_expected_pp"]
DIRECT_NFL_TARGETS = DIRECT_PRIMARY_TARGETS + [
    "favorable_rate_pct", "unfavorable_rate_pct", "median_retreat_depth",
    "median_lateral_mobility", "pressure_rate_pct",
]
DIRECT_COUNT_ANCHORS = {
    "players": 66, "opportunities": 47587, "games": 688, "pressures": 4020,
    "linked_columns": 100, "eligible_features": 32, "actual_iol": 39, "actual_t": 27,
    "associations": 1792, "primary_adjusted": 64, "primary_fdr_significant": 0,
    "joint_exploratory_signals": 0, "robustness_comparisons": 192,
    "player_exclusions": 8388, "draft_year_exclusions": 576,
    "position_contrasts": 64, "stable_exploratory": 14, "notable_position_contrasts": 2,
}

# Predictive evaluation (10_predictive_evaluation.ipynb, Cells 2–4).
DEFAULT_PREDICTIVE_REFERENCE_DIR = PROJECT_ROOT / "outputs" / "exploration" / "predictive_evaluation"
PREDICTIVE_TRADITIONAL_MAP = [
    ("combine_height", "height", "Physical"), ("combine_weight", "weight", "Physical"),
    ("arm_length", "arm_length", "Physical"), ("hand_size", "hand_size", "Physical"),
    ("wing_span", "wingspan", "Physical"), ("forty", "forty", "Athletic testing"),
    ("ten_yd_split", "ten_yard_split", "Athletic testing"), ("bench_reps", "bench_press", "Athletic testing"),
    ("vertical", "vertical_jump", "Athletic testing"), ("broad_jump", "broad_jump", "Athletic testing"),
    ("three_cone", "three_cone", "Athletic testing"), ("short_shuttle", "short_shuttle", "Athletic testing"),
]
PREDICTIVE_TARGET_CONFIG = {
    "depth_feature": DEPTH_FEATURE, "lateral_feature": LATERAL_FEATURE, "outcome": "pressure_flag",
    "context_features": CONTEXT_FEATURES, "lower_quantile": 1/3, "upper_quantile": 2/3,
    "minimum_player_opportunities": 100, "minimum_player_games": 1,
    "context_cv_splits": 5, "context_model_C": 1.0, "random_state": 42,
}
PREDICTIVE_MODEL_CONFIG = {
    "random_state": 42, "inner_cv_folds": 5, "ridge_alphas": [0.1, 1.0, 10.0, 100.0, 1000.0],
    "primary_metric": "MAE", "outer_validation": "Leave-one-draft-class-out",
    "target_construction": "Fold-specific", "position_column": "combine_position_group",
}
PREDICTIVE_MODEL_LABELS = {
    "M0": "Population mean", "M1": "Physical profile", "M2": "Traditional Combine",
    "M3": "Tracking movement", "M4": "Combined", "M5": "Position-aware combined",
}
PREDICTIVE_FORBIDDEN = ["nfl_id", "display_name", "nfl_alignment_group", "opportunities",
                       *DIRECT_PRIMARY_TARGETS, "draft_year"]
PREDICTIVE_COMPARISONS = [
    ("M1", "M2", "Traditional athletic testing"), ("M1", "M3", "Tracking movement"),
    ("M2", "M3", "Movement vs. traditional"), ("M2", "M4", "Incremental movement value"),
    ("M3", "M4", "Incremental traditional value"), ("M4", "M5", "Position-specific interactions"),
]
PREDICTIVE_PREP_ANCHORS = {
    "players": 66, "integrated_columns": 56, "physical_features": 5, "athletic_features": 7,
    "movement_features": 32, "primary_targets": 2, "candidate_models": 6,
    "target_opportunities": 47587, "target_games": 688, "target_pressures": 4020,
    "draft_2023_players": 23, "draft_2024_players": 23, "draft_2025_players": 20,
    "smoke_training_players": 52, "smoke_testing_players": 14,
    "smoke_training_opportunities": 39461, "smoke_testing_opportunities": 8126,
}
PREDICTIVE_MODEL_ANCHORS = {
    "outer_folds": 3, "inner_folds": 15, "oof_predictions": 792,
    "selected_parameter_rows": 36, "tuning_rows": 150, "overall_performance_rows": 12,
    "class_performance_rows": 36, "incremental_comparisons": 12,
}
PREDICTIVE_MAE_ANCHORS = {
    "mpb_m0_mae": 8.870, "mpb_m2_mae": 9.899, "mpb_m4_mae": 10.174,
    "poe_m0_mae": 2.304, "poe_m2_mae": 2.346, "poe_m4_mae": 2.281,
    "mpb_m2_vs_m4_improvement_pp": -0.275, "poe_m2_vs_m4_improvement_pp": 0.065,
}

# Locked paired evaluation and sensitivity settings (original predictive evaluation).
PREDICTIVE_EVALUATION_CONFIG = {
    "random_seed": 42,
    "bootstrap_iterations": 10000,
    "confidence_level": 0.95,
    "bootstrap_unit": "player",
    "bootstrap_stratification": "draft_year",
    "primary_comparison": "M2_vs_M4",
    "model_retraining": False
}

PREDICTIVE_EVALUATION_COMPARISONS = [
    ("M2", "M4", "Incremental movement value"),
    ("M0", "M3", "Movement vs population mean"),
    ("M1", "M3", "Movement vs physical profile"),
    ("M2", "M3", "Movement vs traditional testing"),
    ("M4", "M5", "Position-specific interactions")
]

PREDICTIVE_ROBUSTNESS_CONFIG = {
    "random_seed": 42,
    "outer_folds": 5,
    "outer_repeats": 10,
    "inner_folds": 5,
    "bootstrap_iterations": 10000,
    "models": ["M0", "M1", "M2", "M3", "M4"],
    "primary_validation": "Leave-one-draft-class-out"
}

# Historical sensitivity checkpoints, used only after calculating the evidence.
PREDICTIVE_PAIRED_COUNT_ANCHORS = {
    "paired_player_prediction_errors.csv": 660,
    "predictive_paired_evidence.csv": 10,
    "predictive_subgroup_evidence.csv": 50,
    "predictive_class_rankings.csv": 36,
    "predictive_ranking_summary.csv": 12,
    "primary_predictive_evidence.csv": 2,
}
PREDICTIVE_ROBUSTNESS_COUNT_ANCHORS = {
    "repeated_cv_predictions.csv": 6600,
    "repeated_cv_performance.csv": 100,
    "repeated_cv_summary.csv": 10,
    "repeated_cv_comparisons.csv": 80,
    "repeated_cv_incremental_summary.csv": 8,
    "fixed_target_predictions.csv": 660,
    "fixed_target_performance.csv": 10,
    "target_sensitivity_summary.csv": 10,
    "predictive_availability_sensitivity.csv": 30,
    "predictive_position_contrasts.csv": 10,
    "predictive_validation_sensitivity.csv": 18,
}
PREDICTIVE_PAIRED_ROUNDED_ANCHORS = {
    "mpb_ci_lower_pp": -1.263, "mpb_ci_upper_pp": 0.754,
    "poe_ci_lower_pp": -0.006, "poe_ci_upper_pp": 0.139,
    "mpb_improved_players": 33, "poe_improved_players": 35,
}
PREDICTIVE_ROBUSTNESS_ROUNDED_ANCHORS = {
    "mpb_repeated_improvement_pp": 0.268, "poe_repeated_improvement_pp": 0.012,
    "mpb_fixed_improvement_pp": -0.362, "poe_fixed_improvement_pp": 0.033,
    "mpb_positive_repeats": 6, "poe_positive_repeats": 5,
    "poe_iol_minus_tackle_improvement_pp": 0.218,
}

# Step 08A: prespecified descriptive case-selection rules. These do not
# change cohort eligibility, train a model, or define new effectiveness metrics.
CASE_STUDY_CONFIG = {
    "version": "1.0",
    "play_rusher_count": 1,
    "play_window_seconds": 1.0,
    "play_cases": [
        {"case": "joint_contrast", "clean_profile": "Low/High", "pressure_profile": "High/Low"},
        {"case": "low_depth_high_lateral_counterexample", "clean_profile": "Low/High", "pressure_profile": "Low/High"},
        {"case": "high_depth_low_lateral_counterexample", "clean_profile": "High/Low", "pressure_profile": "High/Low"},
    ],
    "play_match_columns": ["nfl_id", "lined_up_position", "offense_formation", "season", "pass_rushers_encountered"],
    "play_max_pairs_per_case_alignment": 5,
    "player_min_opportunities": 100,
    "player_min_games": 5,
    "player_min_reference_group": 5,
    "player_min_nfl_feature_support": NFL_PROFILE_MIN_BASE,
    "player_low_percentile": 0.25,
    "player_high_percentile": 0.75,
    "trait_features": [
        "drop_onset_1p0s_depth_gain",
        "mirror_lateral_p90_abs_velocity",
        "wave_lateral_braking_rate_median",
        "wave_lateral_reacceleration_rate_median",
    ],
    "trait_min_percentile_gap": 0.50,
    "trait_min_contrasting_dimensions": 2,
    "trait_max_pairs_per_class_position": 3,
    "translation_max_pairs_per_relationship_position_band": 3,
    "effectiveness_max_pairs_per_position_band": 3,
}

# Step 08B approved inspection shortlist (not final publication selections).
# Freeze player/play identity as well as ranks so a changed 08A run cannot silently
# substitute a different example. A revised shortlist requires explicit review.
CASE_INSPECTION_CONFIG = {
    "version": "1.0",
    "play_pairs": [
        ["PLAY-joint_contrast-T-01", 57126, 2024121901, 1222, 2024121901, 1868],
        ["PLAY-joint_contrast-C-01", 57238, 2025121411, 1179, 2025121411, 2550],
        ["PLAY-joint_contrast-G-01", 55924, 2024110302, 311, 2024110302, 1756],
        ["PLAY-low_depth_high_lateral_counterexample-C-01", 57238, 2026010405, 3306, 2026010405, 878],
        ["PLAY-high_depth_low_lateral_counterexample-C-02", 57165, 2024112407, 3990, 2024112407, 3356],
    ],
    "translation_pairs": [
        ["TRANSLATION-03-IOL-Low-01", 57165, 57172],
        ["TRANSLATION-01-T-High-01", 57150, 57128],
    ],
    "trait_pairs": [
        ["TRAIT-2024-IOL-02", 57172, 57194],
        ["TRAIT-2024-T-02", 57128, 57183],
    ],
    "effectiveness_pairs": [
        ["EFFECTIVENESS-MPB-POE-IOL-Low-02", 57172, 57238],
    ],
    "window_s": 1.0,
    "plot_dpi": 180,
    "numeric_atol": 1e-7,
    "numeric_rtol": 1e-7,
}

# Step 08C: final selection after reviewing 08B. These are illustrations,
# not an additional hypothesis test. Run case-finalize to approve this plan.
CASE_PUBLICATION_CONFIG = {
    "version": "1.0",
    "drill_example_player_id": 57150,
    "drill_example_recordings": {"drop": [106, 107], "wave": [105], "mirror": [108]},
    "pair_decisions": {
        "PLAY-joint_contrast-T-01": {
            "figure": "F01", "disposition": "primary",
            "reason": "Same player, game, alignment, formation, and recorded rusher count; contrasting movement profiles and pressure attribution.",
            "caveat": "Different down/distance and play context; snap-relative focal lineman path only. No assignment, contact, defender identity, or causal inference."
        },
        "PLAY-joint_contrast-C-01": {
            "figure": "", "disposition": "reserve",
            "reason": "Alternative within-player movement contrast retained, not required in the main figure.",
            "caveat": "Different dropback duration and play circumstances."
        },
        "PLAY-joint_contrast-G-01": {
            "figure": "", "disposition": "reserve",
            "reason": "Alternative guard contrast retained, not required in the main figure.",
            "caveat": "Different down, distance and dropback duration; pressure attribution is not play success."
        },
        "PLAY-low_depth_high_lateral_counterexample-C-01": {
            "figure": "", "disposition": "counterexample",
            "reason": "Similar low-depth/high-lateral profile with differing recorded pressure outcomes.",
            "caveat": "Different signed directions and exposure; no deterministic movement rule."
        },
        "PLAY-high_depth_low_lateral_counterexample-C-02": {
            "figure": "", "disposition": "counterexample",
            "reason": "Similar high-depth/low-lateral profile with differing recorded pressure outcomes.",
            "caveat": "Different dropback exposure; no deterministic movement rule."
        },
        "TRANSLATION-01-T-High-01": {
            "figure": "F04", "disposition": "primary",
            "reason": "Nearly equal early Drop depth, different NFL medians; same draft class and almost exclusively actual tackle alignment.",
            "caveat": "Two vs one Drop records; onset vs snap, overlapping NFL distributions; selected descriptive contrast, not independent evidence."
        },
        "TRANSLATION-03-IOL-Low-01": {
            "figure": "", "disposition": "secondary",
            "reason": "Equal Mirror lateral P90 with different NFL typical values; useful role/context contrast.",
            "caveat": "Actual G/C alignment mixes differ; single Mirror recordings; phase vs first-second window."
        },
        "TRAIT-2024-IOL-02": {
            "figure": "F06", "disposition": "primary",
            "reason": "Same 2024 pre-draft IOL reference group, all actual NFL opportunities at center, contrasting measured traits and later POE.",
            "caveat": "Reference group is small; two Drop attempts each with substantial variation, one Wave and one Mirror each; Beebe Wave has two detected lateral events. Magnitude percentiles are not grades."
        },
        "TRAIT-2024-T-02": {
            "figure": "", "disposition": "reserve",
            "reason": "Alternative tackle trait contrast retained without widening main figure scope.",
            "caveat": "Recording-level sensitivity flags differ; descriptive only."
        },
        "EFFECTIVENESS-MPB-POE-IOL-Low-02": {
            "figure": "", "disposition": "reserve",
            "reason": "Player-level effectiveness contrast kept for transparency, not a separate publication figure.",
            "caveat": "MPB is outcome-informed; POE is pressure over expected, not overall NFL success."
        },
    },
}

# Shared publication theme (figures F01–F07). Use accessible direct labels,
# neutral magnitude colors, and the same typography for all publications.
PUBLICATION_STYLE = {
    "version": "1.0",
    "dpi": 300,
    "font_family": "DejaVu Sans",
    "ink": "#172B3B",
    "muted": "#526575",
    "grid": "#D9E2E7",
    "paper": "#FFFFFF",
    "panel": "#F3F6F7",
    "teal": "#11777C",
    "brick": "#AD483B",
    "slate": "#64748B",
    "blue": "#315A80",
    "gold": "#AB772B",
    "pressure_scale": ["#F9F3E9", "#F0C6AA", "#C66F53", "#8D352E"],
}

# Step 11B: predeclared descriptive positional-demand audit (not score thresholds).
POSITIONAL_DEMAND_CONFIG = {
    "version": "11B-v1",
    "positions": ["C", "G", "T"],
    "primary_metrics": ["nfl_1s_depth_gain", "nfl_1s_lateral_p90_abs_velocity"],
    "secondary_metrics": ["nfl_1s_lateral_travel", "absolute_lateral_endpoint_yd"],
    "quantiles": [0.10, 0.25, 0.50, 0.75, 0.90],
    "weightings": ["opportunity", "player_balanced"],
    "formation_levels": ["SHOTGUN", "OTHER_KNOWN", "UNKNOWN"],
    "distance_levels": ["0-3", "4-6", "7-10", "11+", "UNKNOWN"],
    "slice_min_opportunities": 100,
    "slice_min_players": 10,
    "slice_min_games": 20,
    "within_player_min_opportunities": 30,
    "within_player_min_games": 3,
    "paired_min_players": 5,
    "overlap_bin_widths": [0.25, 0.5, 1.0],
    "primary_overlap_bin_width": 0.5,
    "bootstrap_replicates": 1000,
    "bootstrap_seed": 11027,
    "bootstrap_min_valid_fraction": 0.95,
}
