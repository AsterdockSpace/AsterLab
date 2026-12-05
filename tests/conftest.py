"""What this open edition does not ship, and the tests that are skipped for want of it.

Three things are left out of the repository: the second-generation robots and the payload arm
(``config/robots/worm_2_0*.json``, ``anchor_05m.json`` and their meshes), the internal planning
and research documents, and the training environment (``.venv-train``), which is installed
separately. A test that needs one of them is skipped where it is absent and runs where it is present.
"""
import os
from pathlib import Path

import pytest

# The suite checks the program as it is shown by default: in Chinese, whatever language this machine has chosen.
os.environ["WORMLAB_LANG"] = "zh"

ROOT = Path(__file__).resolve().parents[1]

#: Tests that load a second-generation robot or the payload arm.
NEEDS_LATER_ROBOTS = {
    "test_anchor_layout.py::test_robot_resolution_and_scaled_parameters",
    "test_anchor_layout.py::test_multi_surface_synthesis_zero_torsion_bridges_and_corridor_audit",
    "test_anchor_layout.py::test_apply_layout_to_existing_asset_and_thin_plate_fallback",
    "test_anchor_layout.py::test_cylindrical_hull_layout_on_ir_scope_and_scene",
    "test_anchor_layout.py::test_cross_robot_standing_import_profile_and_layout_cli_exit_code",
    "test_kinematics.py::test_robot_v2_general_offsets_and_cad_meshes_agree",
    "test_policy.py::test_an_evaluation_names_the_robot_it_was_run_on",
    "test_policy.py::test_an_attempt_is_measured_the_same_whoever_drives",
    "test_catalog.py::test_robot_v2_models_and_aligned_anchor_base",
    "test_catalog.py::test_stand_chooses_branch_that_can_descend_on_cylinder_for_077",
    "test_cli_asset.py::test_robot_step_list_scales_text_and_json",
    "test_cli_asset.py::test_seven_legacy_tools_help_and_symbol_reexports",
    "test_cli_asset.py::test_audit_parallel_workers_and_pure_json_stdout",
    "test_physical_ai_step2.py::test_anchor_05m_payload_spec_and_compact_service_scene",
    "test_physical_ai_step2.py::test_l5_vlm_decomposition_and_world_model_precheck_and_momentum_stabilization",
    "test_twin.py::test_a_viewer_that_places_shapes_on_bodies_draws_what_the_model_draws",
    "test_twin.py::test_the_model_is_written_as_meshes_textures_and_a_description",
    "test_twin.py::test_the_model_says_what_place_it_is_in_and_how_to_draw_what_lies_round_it",
    "test_demonstrations.py::test_where_the_robot_stands_ready_does_not_follow_where_the_target_was_moved",
    "test_demonstrations.py::test_cylinder_a_on_077_docks_and_records_static_source_config_hash",
}
#: Tests that build or check the full set of documents.
NEEDS_INTERNAL_DOCS = {
    "test_cli_ops.py::test_docs_check",
    "test_cli_ops.py::test_asterworm_figures_and_pdf_doc_targets",
}
#: Tests that call tools which only run in the training environment.
NEEDS_TRAINING_ENV = {
    "test_cli_data.py::test_split_and_export_verify_only",
    "test_cli_data.py::test_export_with_one_thread_finishes",
}

ABSENT = (
    (NEEDS_LATER_ROBOTS, ROOT / "config" / "robots" / "worm_2_0.json", "needs the second-generation robot files, which this edition does not ship"),
    (NEEDS_INTERNAL_DOCS, ROOT / "docs" / "README.md", "needs the full document set, which this edition does not ship"),
    (NEEDS_TRAINING_ENV, ROOT / ".venv-train", "needs the training environment (.venv-train), see requirements-train.txt"),
)


def pytest_collection_modifyitems(config, items):
    for item in items:
        key = f"{Path(str(item.fspath)).name}::{item.originalname or item.name}"
        for names, needed, why in ABSENT:
            if key in names and not needed.exists():
                item.add_marker(pytest.mark.skip(reason=why))
