"""Verify rectangular surfaces, all scene cycles and native logo docking."""
from __future__ import annotations

import argparse
import json
import time

from wormlab.cli import ROOT
from wormlab.i18n import tr

OUTPUT = ROOT / "outputs/scene_refinements"


def attachment_error(c):
    import numpy as np
    from wormlab.kinematics import inverse, pose_error
    from wormlab.scenarios import FLIP_B

    local=inverse(np.asarray(c.scene.prop['board_pose'])) @ c.scene.prop_grasp_pose('A')
    port=c.physics.prop_pose() @ local
    mate=port if c.free_end=='A' else port @ FLIP_B
    return pose_error(c.physics.tcp(c.free_end),mate)


def visible_mount_gap(c):
    import numpy as np

    connector=c.physics.optical_annuli[f'gripper_{c.free_end}_visual']
    face=connector['position'].copy();face[2]+=connector['half']*(-1 if c.free_end=='A' else 1)
    tcp=c.physics.tcp(c.free_end);face_world=tcp[:3,3]+tcp[:3,:3] @ face
    sleeve=c.physics.optical_annuli['back_center_mount']
    tip=sleeve['position']-sleeve['rotation'][:,2]*sleeve['half']
    board=c.physics.prop_pose();tip_world=board[:3,3]+board[:3,:3] @ tip
    return float(np.linalg.norm(face_world-tip_world))


def verify_physics(paths=None):
    import numpy as np
    from wormlab.controller import Controller
    from wormlab.routes import RouteRunner
    from wormlab.scenarios import load_scene, scene_paths
    from wormlab.surfaces import surface_layout

    OUTPUT.mkdir(parents=True,exist_ok=True);(OUTPUT/'physics').mkdir(parents=True,exist_ok=True);rows=[]
    for path in scene_paths() if paths is None else paths:
        c=Controller(scene=load_scene(path));runner=RouteRunner(c,loop=True);runner.start()
        layout=surface_layout(c.scene);plans=[];mount_errors=[];started=time.perf_counter()
        for key,value in layout.items():
            if not value['visible']:continue
            np.testing.assert_allclose(c.physics.model.geom(key).size,value['size'])
        while runner.active and runner.cycles<2:
            if runner.needs_plan:
                job=runner.request()
                if job:
                    result=c.plan_target()
                    assert result.success,(path.name,job['kind'],result.message)
                    if job['kind'] in ('dock','grasp'):
                        d=result.diagnostics
                        assert d['no_direct_fallback'] and d['standoff_m']==.08
                        assert [s['kind'] for s in d['stages']][-2:]==['prealignment','approach']
                    plans.append(dict(kind=job['kind'],method=result.method))
                    runner.accept(result)
            c.step(25);runner.update()
            if c.prop_held:
                error=attachment_error(c);mount_errors.append(error)
                assert error[0]<1e-10 and error[1]<1e-10,error
                assert visible_mount_gap(c)<1e-10
            if time.perf_counter()-started>240:raise AssertionError((path.name,'execution deadline'))
        assert runner.failure is None and runner.cycles==2,(path.name,runner.failure,runner.cycles)
        dock_legs=[leg for leg in runner.completed_legs if leg['kind'] in ('dock','grasp')]
        assert all(leg['prealigned'] and leg['max_lateral_error_m']<.0015 for leg in dock_legs)
        row=dict(scene=path.name,cycles=runner.cycles,docking_legs=len(dock_legs),
                 prealignment_gates=sum(e['kind']=='docking_prealigned' for e in c.events),
                 grasp_gates=sum(e['kind']=='docking_prealigned' and e.get('target_kind')=='prop' for e in c.events),
                 surfaces={key:value['size_m'] for key,value in layout.items() if value['visible']},
                 max_mount_gap_m=max((e[0] for e in mount_errors),default=0),plans=plans)
        if c.scene.prop:
            assert row['grasp_gates']==2 and not c.prop_held
            np.testing.assert_allclose(c.physics.prop_pose(),c.scene.prop['board_pose'],atol=1e-12)
        rows.append(row)
        (OUTPUT/'physics'/f'{path.stem}.json').write_text(json.dumps(row,ensure_ascii=False,indent=2),encoding='utf-8')
        print(f"{path.name}: two cycles passed; {len(dock_legs)} prealigned docking legs",flush=True)
    report=dict(success=True,scenes=rows)
    (OUTPUT/'physics_verification.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
    return report


def verify_ui():
    import numpy as np
    from wormlab.qt_runtime import prepare_qt_plugins
    prepare_qt_plugins()
    from PySide6.QtCore import Qt
    from PySide6.QtTest import QTest
    from PySide6.QtWidgets import QApplication
    from PIL import Image
    from wormlab.scenarios import load_scene
    from wormlab.workbench import Workbench
    app=QApplication.instance() or QApplication([]);w=Workbench();w.show();app.processEvents();w.timer.stop()
    OUTPUT.mkdir(parents=True,exist_ok=True);checks={};layouts=[]
    def render():
        w.canvas.repaint()
        w.refresh();app.processEvents();w.hud.layout_hud();app.processEvents()
    try:
        w.tabs.setCurrentIndex(w.ENVIRONMENT_PAGE)
        w.surface_auto.setChecked(False)
        w.surface_fields[0].setValue(2600);w.surface_fields[1].setValue(400)
        w.apply_surface_settings();render()
        np.testing.assert_allclose(w.controller.physics.model.geom('ground').size[:2]*2,[2.6,.4])
        saved=w.save_scene_to(OUTPUT/'manual_surface_scene.json')
        assert load_scene(saved).surfaces['ground']['size_m']==[2.6,.4]
        w.surface_auto.setChecked(True);w.surface_margin.setValue(150);w.apply_surface_settings();render()
        np.testing.assert_allclose(w.controller.physics.model.geom('ground').size[:2]*2,[2.3,.3])
        checks['manual_dimensions_auto_fit_and_scene_save']=True
        w.scene_combo.setCurrentIndex(2);w.tabs.setCurrentIndex(w.CONTROL_PAGE);render()
        assert w.controller.scene.id=='transition'
        assert w.metrics.text().splitlines()[1].startswith('目标误差')
        for width,height in ((1100,720),(1280,900),(1600,900),(1724,1068)):
            w.resize(width,height);render();deck=w.hud
            buttons=deck.rail_buttons
            for button in buttons:
                assert button.width()>=button.fontMetrics().horizontalAdvance(button.text())+8
                assert deck.rail.rect().contains(button.mapTo(deck.rail,button.rect().bottomRight()))
            assert not deck.rail.geometry().intersects(deck.left.geometry())
            assert deck.log_panel.y()==deck.overview.geometry().bottom()+13
            assert deck.log_panel.geometry().bottom()==deck.height()-29,(width,height,deck.size(),deck.log_panel.geometry())
            assert not deck.overview.geometry().intersects(deck.log_panel.geometry())
            assert not deck.telemetry.geometry().intersects(deck.overview.geometry())
            for panel in deck.panels:assert deck.rect().contains(panel.geometry()),(width,panel.heading.text(),panel.geometry())
            assert w.metrics.minimumHeight()!=w.metrics.maximumHeight()
            layouts.append(dict(width=width,height=height,log_height=deck.log_panel.height(),rail_width=deck.rail.width()))
            w.grab().save(str(OUTPUT/f'hud_{width}x{height}.png'))
        checks['rail_text_visible_target_error_separate_and_logs_fill_remaining_height']=True
        w.resize(1600,1000);w.loop_box.setChecked(False);w.speed.setValue(4)
        w.start_route();deadline=time.perf_counter()+90;grasp_saved=False
        while w.runner.active and time.perf_counter()<deadline:
            app.processEvents()
            if w._busy:QTest.qWait(10)
            w._last_wall=time.perf_counter()-.1;w.tick()
            if w.controller.prop_held and not grasp_saved:
                assert w.runner.completed_legs[-1]['kind']=='grasp' and w.runner.completed_legs[-1]['prealigned']
                error=attachment_error(w.controller);assert error[0]<1e-10 and error[1]<1e-10
                assert visible_mount_gap(w.controller)<1e-10
                QTest.keyClick(w.canvas,Qt.Key.Key_Space);assert w.runner.paused
                frozen=w.controller.physics.data.qpos.copy()
                midpoint=(w.controller.physics.prop_pose()[:3,3]+w.controller.physics.tcp('B')[:3,3])/2
                w.view.camera.lookat[:]=midpoint;w.view.camera.distance=.95;w.view.camera.azimuth=25;w.view.camera.elevation=-22
                w.tick();render()
                np.testing.assert_array_equal(w.controller.physics.data.qpos,frozen)
                w.grab().save(str(OUTPUT/'logo_docked_hud.png'))
                Image.fromarray(w.view.render()).save(OUTPUT/'logo_docked_closeup.png')
                checks['logo_prealigned_mount_has_no_axial_gap_and_pause_keeps_attachment']=True
                QTest.keyClick(w.canvas,Qt.Key.Key_Space);grasp_saved=True
        assert w.runner.cycles==1 and w.runner.failure is None,(w.runner.stage,w.controller.message)
        assert grasp_saved and not w.controller.prop_held
        checks['native_logo_pickup_display_place_and_return']=True
        report=dict(success=True,checks=checks,layouts=layouts)
        (OUTPUT/'ui_verification.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
        return report
    finally:w.close()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0] if __doc__ else "Verify rectangular surfaces and docking")
    parser.add_argument('--ui-only', action='store_true', help=tr("仅运行 UI 交互验证"))
    parser.add_argument('--scene', action='append', help=tr("指定测试场景名称"))
    args = parser.parse_args(argv)
    report = verify_ui() if args.ui_only else verify_physics(None if args.scene is None else [ROOT/'scenes'/name for name in args.scene])
    print(json.dumps({key:value for key,value in report.items() if key!='scenes'}, ensure_ascii=False), flush=True)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())