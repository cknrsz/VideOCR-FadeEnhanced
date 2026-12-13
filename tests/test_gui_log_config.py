"""Tests for VideOCR GUI diagnostic logging config, INI migration, CLI arg generation, and language files."""
from __future__ import annotations

import ast
import configparser
import copy
import json
import os
import pathlib
import tempfile
import unittest
from typing import Any
from unittest.mock import patch

REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
VIDEOCR_PY = REPO_ROOT / 'VideOCR.py'
LANGUAGES_DIR = REPO_ROOT / 'languages'

EXPECTED_LANG_CODES = {
    'ar', 'ch', 'de', 'en', 'es', 'fr', 'id', 'it',
    'ja', 'ko', 'pt', 'ru', 'sl', 'th', 'vi',
}

REQUIRED_LOG_LANG_KEYS = (
    'chk_save_ocr_logs',
    'tip_save_ocr_logs',
    'lbl_log_level',
    'tip_log_level',
    'log_level_basic',
    'log_level_enhanced',
    'lbl_log_retention_note',
    'tip_log_retention_note',
    'lbl_ocr_logs_dir',
    'tip_ocr_logs_dir',
    'btn_open_folder',
    'error_log_dir_not_found',
)


class _ModuleNamespace:
    """Attribute proxy backed by the executed module globals dict."""

    def __init__(self, globals_dict: dict[str, Any]) -> None:
        object.__setattr__(self, '_globals', globals_dict)

    def __getattr__(self, name: str) -> Any:
        g = object.__getattribute__(self, '_globals')
        if name in g:
            return g[name]
        raise AttributeError(name)

    def __setattr__(self, name: str, value: Any) -> None:
        object.__getattribute__(self, '_globals')[name] = value


def _load_videocr_namespace() -> _ModuleNamespace:
    """Loads constants and helper functions from VideOCR.py without starting the GUI event loop."""
    source = VIDEOCR_PY.read_text(encoding='utf-8')
    tree = ast.parse(source, filename=str(VIDEOCR_PY))

    skip_assign_targets = {
        'gui_scale_multiplier',
        'graph_size',
        'tab1_content',
        'tab1_layout',
        'tab_batch_content',
        'tab_batch_layout',
        'tab2_content',
        'tab2_layout',
        'tab3_layout',
        'layout',
        'window',
        'video_manager',
        'graph',
        'issues_link_element',
        'releases_link_element',
        'check_for_updates_checked_at_start',
        'save_in_video_dir_checked_at_start',
        'brightness_last_event_time',
        'pending_brightness_update',
        'available_languages',
    }

    selected_nodes: list[ast.stmt] = []
    for node in tree.body:
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            # Skip platform/GUI-heavy optional imports not needed for config/arg helpers
            if isinstance(node, ast.Import) and any(
                alias.name in {'av', 'psgdnd', 'psutil', 'PyTaskbar', 'PySimpleGUI'}
                for alias in node.names
            ):
                continue
            if isinstance(node, ast.ImportFrom) and node.module in {'winotify', 'plyer', 'wakepy', '_version'}:
                continue
            selected_nodes.append(node)
        elif isinstance(node, ast.FunctionDef):
            selected_nodes.append(node)
        elif isinstance(node, ast.Assign):
            names = {t.id for t in node.targets if isinstance(t, ast.Name)}
            if names & skip_assign_targets:
                continue
            # Stop copying raw assignments once we reach GUI layout section
            if node.lineno >= 2824:
                if names & {'OCR_SETTINGS_RESET_KEYS', 'VIDEOCR_SETTINGS_RESET_KEYS', 'KEYS_TO_AUTOSAVE'}:
                    selected_nodes.append(node)
                continue
            selected_nodes.append(node)
        elif isinstance(node, ast.AnnAssign):
            target = node.target
            if isinstance(target, ast.Name) and target.id in skip_assign_targets:
                continue
            if node.lineno < 2824:
                selected_nodes.append(node)
        elif node.lineno < 500 and isinstance(node, (ast.Try, ast.Expr, ast.If)):
            # Include top-level list sorts and DEFAULT_DOCUMENTS_DIR initialization
            if isinstance(node, ast.If) and any(
                'ctypes' in ast.dump(sub) or 'PyTaskbar' in ast.dump(sub) for sub in ast.walk(node)
            ):
                continue
            selected_nodes.append(node)

    # Ensure KEYS_TO_AUTOSAVE (defined below GUI layout) is included
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(
            isinstance(t, ast.Name) and t.id == 'KEYS_TO_AUTOSAVE' for t in node.targets
        ):
            selected_nodes.append(node)

    module_ast = ast.Module(body=selected_nodes, type_ignores=[])
    ast.fix_missing_locations(module_ast)

    class _DummyButton:
        pass

    class _DummyCheckbox:
        pass

    class _DummySG:
        Button = _DummyButton
        Checkbox = _DummyCheckbox
        Window = Any
        Element = Any

        @staticmethod
        def popup_error(*_args: Any, **_kwargs: Any) -> None:
            pass

    namespace: dict[str, Any] = {
        '__name__': 'videocr_gui_test_ns',
        '__file__': str(VIDEOCR_PY),
        '__version__': '0.0.0-test',
        'sg': _DummySG,
        'PROGRAM_VERSION': '0.0.0-test',
        'APP_DIR': str(REPO_ROOT),
        'LANGUAGES_DIR': str(LANGUAGES_DIR),
        'VIDEOCR_PATH': 'videocr-cli.exe',
        'ICON_PATH': '',
        'gui_scale_multiplier': None,
        'available_languages': {'English': 'en', '中文': 'ch'},
        'video_path': 'sample.mp4',
        'original_frame_width': 1920,
        'original_frame_height': 1080,
        'video_duration_ms': 10000.0,
        'current_time_ms': 0.0,
    }
    with tempfile.TemporaryDirectory() as config_root, patch.dict(
        os.environ, APPDATA=config_root, XDG_CONFIG_HOME=config_root
    ):
        exec(compile(module_ast, filename=str(VIDEOCR_PY), mode='exec'), namespace)
    namespace['VIDEOCR_PATH'] = 'videocr-cli.exe'
    namespace['LANGUAGES_DIR'] = str(LANGUAGES_DIR)
    namespace['available_languages'] = {'English': 'en', '中文': 'ch'}
    namespace['video_path'] = 'sample.mp4'
    namespace['video_duration_ms'] = 10000.0
    namespace['original_frame_width'] = 1920
    namespace['original_frame_height'] = 1080
    namespace['log_error'] = lambda msg, log_name='error_log.txt': ''
    return _ModuleNamespace(namespace)


class _FakeComboWidget:
    def __init__(self, element: _FakeElement) -> None:
        self._el = element

    def current(self) -> int:
        if self._el.values and self._el.value in self._el.values:
            return self._el.values.index(self._el.value)
        return 0

    def get(self) -> Any:
        return self._el.value


class _FakeTableWidget:
    def heading(self, *_args: Any, **_kwargs: Any) -> None:
        pass


class _FakeTabGroupWidget:
    def tab(self, *_args: Any, **_kwargs: Any) -> None:
        pass


class _FakeElement:
    def __init__(self, initial_value: Any = None, values: list[Any] | None = None, *, is_table: bool = False, is_tabgroup: bool = False) -> None:
        self.value = initial_value
        self.values = list(values) if values is not None else []
        self.text = ''
        self.disabled = False
        self.readonly = False
        self.visible = True
        self.tooltip = ''
        self.right_click_menu: Any = None
        if is_table:
            self.Widget: Any = _FakeTableWidget()
        elif is_tabgroup:
            self.Widget: Any = _FakeTabGroupWidget()
        else:
            self.Widget = _FakeComboWidget(self)

    def update(self, *args: Any, **kwargs: Any) -> None:
        if args:
            self.value = args[0]
        if 'value' in kwargs:
            self.value = kwargs['value']
        if 'values' in kwargs:
            self.values = list(kwargs['values'])
        if 'text' in kwargs:
            self.text = kwargs['text']
        if 'disabled' in kwargs:
            self.disabled = bool(kwargs['disabled'])
        if 'readonly' in kwargs:
            self.readonly = bool(kwargs['readonly'])
        if 'visible' in kwargs:
            self.visible = bool(kwargs['visible'])

    def get(self) -> Any:
        return self.value

    def get_text(self) -> str:
        return self.text

    def SetTooltip(self, text: str) -> None:
        self.tooltip = text

    def set_right_click_menu(self, menu: Any) -> None:
        self.right_click_menu = menu


class _FakeWindow:
    def __init__(self, ns: _ModuleNamespace) -> None:
        defaults = ns.get_default_settings()
        self._elements: dict[str, _FakeElement] = {
            '-TABGROUP-': _FakeElement(is_tabgroup=True),
            '-TAB-VIDEO-': _FakeElement(),
            '-TAB-BATCH-': _FakeElement(),
            '-TAB-ADVANCED-': _FakeElement(),
            '-TAB-ABOUT-': _FakeElement(),
            '-BATCH-TABLE-': _FakeElement(is_table=True),
            '-UI_LANG_COMBO-': _FakeElement('English', ['English', '中文']),
            '-LANG_COMBO-': _FakeElement(defaults['-LANG_COMBO-'], list(ns.paddle_display_names)),
            '-SUBTITLE_POS_COMBO-': _FakeElement('Center', ['Center', 'Left', 'Right', 'Any']),
            '-POST_ACTION-': _FakeElement('Do Nothing', ['Do Nothing']),
            '--det_model': _FakeElement('Server (High Accuracy)', ['Standard (Mobile/Small)', 'Server (High Accuracy)', 'Manga (PP-OCRv6_manga)']),
            '--rec_model': _FakeElement('Hayai v2.7 (JA)', ['Standard (Mobile/Small)', 'Server (High Accuracy)', 'Manga (PP-OCRv6_manga)', 'Hayai v2.7 (JA)', ns.LENS_LABEL]),
            '--subtitle_alignment': _FakeElement('Bottom-Center', ['Bottom-Center']),
            '--subtitle_alignment2': _FakeElement('Bottom-Center', ['Bottom-Center']),
            'gui_scaling': _FakeElement('System Default', ['System Default']),
            'frame_change_method': _FakeElement('Block MAE', ['SSIM', 'Block MAE']),
            '--save_ocr_logs': _FakeElement(defaults['--save_ocr_logs']),
            '--log_level': _FakeElement('Enhanced (With Images)', ['Basic (Metadata Only)', 'Enhanced (With Images)']),
            '--log_dir': _FakeElement(defaults['--log_dir']),
            '-LBL-LOG_LEVEL-': _FakeElement('Diagnostic Log Level:'),
            '-LBL-LOG_RETENTION_NOTE-': _FakeElement('(Keeps last 3 finished runs)'),
            '-LBL-OCR_LOGS_DIR-': _FakeElement('OCR Log Output Directory:'),
            '-BTN-OCR_LOGS_FOLDER_BROWSE-': _FakeElement(),
            '-BTN-OPEN_OCR_LOGS_DIR-': _FakeElement(),
            '-SSIM-SETTINGS-': _FakeElement(),
            '-MAE-SETTINGS-': _FakeElement(),
            '-TAB2_COL-': _FakeElement(),
            '-BTN-PAUSE-': _FakeElement(),
            '-BTN-BATCH-PAUSE-': _FakeElement(),
            '-BTN-RUN-': _FakeElement(),
            '-BTN-ADD-BATCH-': _FakeElement(),
            '--output': _FakeElement('out.srt'),
            '--time_start': _FakeElement('0:00'),
            '--time_end': _FakeElement(''),
        }
        self._elements['-TAB2_COL-'].contents_changed = lambda: None  # type: ignore[attr-defined]
        for key, val in defaults.items():
            if key not in self._elements:
                self._elements[key] = _FakeElement(val)
        self.AllKeysDict = self._elements
        self.crop_boxes: list[dict[str, Any]] = []
        self.saved_crop_boxes_from_config: list[dict[str, Any]] = []

    def __getitem__(self, key: str) -> _FakeElement:
        return self._elements[key]

    def values_dict(self) -> dict[str, Any]:
        return {k: el.value for k, el in self._elements.items()}

    def read(self, timeout: int = 0) -> tuple[None, dict[str, Any]]:
        return None, self.values_dict()

    def refresh(self) -> None:
        pass


class GuiLogConfigTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.ns = _load_videocr_namespace()

    def setUp(self) -> None:
        self.ns.LANG = json.loads((LANGUAGES_DIR / 'en.json').read_text(encoding='utf-8'))
        self.ns.video_time_ranges = {}

    def test_defaults_and_key_lists_use_new_logging_keys(self) -> None:
        defaults = self.ns.get_default_settings()
        self.assertIs(defaults['--save_ocr_logs'], False)
        self.assertEqual(defaults['--log_level'], 'enhanced')
        self.assertEqual(defaults['--log_dir'], self.ns.DEFAULT_OCR_LOGS_DIR)
        self.assertNotIn('--save_ocr_images', defaults)
        self.assertNotIn('--ocr_images_output_dir', defaults)

        for key in ('--save_ocr_logs', '--log_level', '--log_dir'):
            self.assertIn(key, self.ns.OCR_SETTINGS_RESET_KEYS)
            self.assertIn(key, self.ns.KEYS_TO_AUTOSAVE)
        for legacy_key in ('--save_ocr_images', '--ocr_images_output_dir'):
            self.assertNotIn(legacy_key, self.ns.OCR_SETTINGS_RESET_KEYS)
            self.assertNotIn(legacy_key, self.ns.KEYS_TO_AUTOSAVE)

    def test_ini_migration_preserves_disabled_legacy_setting(self) -> None:
        migrated = self.ns.migrate_log_settings({
            '--save_ocr_images': 'False',
            '--ocr_images_output_dir': 'D:/legacy/ocr_imgs',
        })
        self.assertIs(migrated['--save_ocr_logs'], False)
        self.assertEqual(migrated['--log_level'], 'enhanced')
        self.assertEqual(migrated['--log_dir'], 'D:/legacy/ocr_imgs')

    def test_ini_migration_enabled_legacy_and_absent_legacy_defaults(self) -> None:
        migrated_enabled = self.ns.migrate_log_settings({
            '--save_ocr_images': 'True',
            '--ocr_images_output_dir': 'E:/custom_logs',
        })
        self.assertIs(migrated_enabled['--save_ocr_logs'], True)
        self.assertEqual(migrated_enabled['--log_level'], 'enhanced')
        self.assertEqual(migrated_enabled['--log_dir'], 'E:/custom_logs')

        migrated_empty = self.ns.migrate_log_settings({})
        self.assertIs(migrated_empty['--save_ocr_logs'], True)
        self.assertEqual(migrated_empty['--log_level'], 'enhanced')
        self.assertEqual(migrated_empty['--log_dir'], self.ns.DEFAULT_OCR_LOGS_DIR)

    def test_ini_migration_reads_new_keys_and_handles_invalid_level(self) -> None:
        migrated_basic = self.ns.migrate_log_settings({
            '--save_ocr_logs': 'True',
            '--log_level': 'basic',
            '--log_dir': 'E:/diag',
            '--save_ocr_images': 'False',
        })
        self.assertIs(migrated_basic['--save_ocr_logs'], True)
        self.assertEqual(migrated_basic['--log_level'], 'basic')
        self.assertEqual(migrated_basic['--log_dir'], 'E:/diag')

        migrated_bad_level = self.ns.migrate_log_settings({
            '--save_ocr_logs': 'True',
            '--log_level': 'verbose_bogus',
        })
        self.assertIs(migrated_bad_level['--save_ocr_logs'], True)
        self.assertEqual(migrated_bad_level['--log_level'], 'enhanced')

    def test_load_and_save_settings_migrates_legacy_ini_file(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            ini_path = pathlib.Path(tmpdir) / 'videocr_gui_config.ini'
            ini_path.write_text(
                '[Settings]\n'
                '--language = ch\n'
                '--save_ocr_images = False\n'
                '--ocr_images_output_dir = D:/custom/legacy_dir\n',
                encoding='utf-8',
            )
            old_cfg = self.ns.CONFIG_FILE
            self.ns.CONFIG_FILE = str(ini_path)
            try:
                win = _FakeWindow(self.ns)
                self.ns.load_settings(win)

                self.assertIs(win['--save_ocr_logs'].value, False)
                self.assertEqual(win['--log_dir'].value, 'D:/custom/legacy_dir')
                self.assertTrue(win['--log_level'].disabled)
                self.assertTrue(win['--log_dir'].disabled)
                self.assertTrue(win['-BTN-OCR_LOGS_FOLDER_BROWSE-'].disabled)
                self.assertTrue(win['-BTN-OPEN_OCR_LOGS_DIR-'].disabled)

                saved = configparser.ConfigParser()
                saved.read(ini_path, encoding='utf-8')
                self.assertEqual(saved.get('Settings', '--save_ocr_logs'), 'False')
                self.assertEqual(saved.get('Settings', '--log_level'), 'enhanced')
                self.assertEqual(saved.get('Settings', '--log_dir'), 'D:/custom/legacy_dir')
                self.assertFalse(saved.has_option('Settings', '--save_ocr_images'))
                self.assertFalse(saved.has_option('Settings', '--ocr_images_output_dir'))

                # Now enable logging in Basic mode (using Chinese label) and verify save_settings persists 'basic'
                win['--save_ocr_logs'].update(True)
                self.ns.update_ocr_logs_controls(win, win.values_dict())
                self.assertFalse(win['--log_level'].disabled)
                self.assertFalse(win['--log_dir'].disabled)
                self.assertTrue(win['--log_dir'].readonly)
                self.assertFalse(win['-BTN-OCR_LOGS_FOLDER_BROWSE-'].disabled)
                self.assertFalse(win['-BTN-OPEN_OCR_LOGS_DIR-'].disabled)

                win['--log_level'].update(self.ns.LANG['log_level_basic'])
                self.ns.save_settings(win, win.values_dict())
                saved2 = configparser.ConfigParser()
                saved2.read(ini_path, encoding='utf-8')
                self.assertEqual(saved2.get('Settings', '--save_ocr_logs'), 'True')
                self.assertEqual(saved2.get('Settings', '--log_level'), 'basic')
            finally:
                self.ns.CONFIG_FILE = old_cfg

    def test_cli_arg_generation_off_basic_enhanced(self) -> None:
        win = _FakeWindow(self.ns)
        base_values = win.values_dict()
        base_values['--output'] = 'out.srt'

        # 1. OFF: --save_ocr_logs = False -> --log_level off, no --log_dir, no --save_ocr_images
        off_vals = copy.deepcopy(base_values)
        off_vals['--save_ocr_logs'] = False
        off_vals['--log_level'] = self.ns.LANG['log_level_enhanced']
        off_vals['--log_dir'] = 'D:/diag_logs'
        args_off, errors_off = self.ns.get_processing_args(off_vals, win)
        self.assertIsNone(errors_off)
        self.assertIsNotNone(args_off)
        self.assertEqual(args_off['log_level'], 'off')
        self.assertNotIn('log_dir', args_off)
        self.assertNotIn('save_ocr_images', args_off)
        self.assertNotIn('ocr_images_output_dir', args_off)
        cmd_off = self.ns.build_cli_command(args_off)
        self.assertIn('--log_level', cmd_off)
        self.assertEqual(cmd_off[cmd_off.index('--log_level') + 1], 'off')
        self.assertNotIn('--log_dir', cmd_off)
        self.assertNotIn('--save_ocr_images', cmd_off)

        # 2. BASIC (localized label) -> --log_level basic --log_dir <dir>
        basic_vals = copy.deepcopy(base_values)
        basic_vals['--save_ocr_logs'] = True
        basic_vals['--log_level'] = self.ns.LANG['log_level_basic']
        basic_vals['--log_dir'] = 'D:/diag_logs'
        args_basic, errors_basic = self.ns.get_processing_args(basic_vals, win)
        self.assertIsNone(errors_basic)
        self.assertEqual(args_basic['log_level'], 'basic')
        self.assertEqual(args_basic['log_dir'], 'D:/diag_logs')
        self.assertNotIn('save_ocr_images', args_basic)
        cmd_basic = self.ns.build_cli_command(args_basic)
        self.assertEqual(cmd_basic[cmd_basic.index('--log_level') + 1], 'basic')
        self.assertEqual(cmd_basic[cmd_basic.index('--log_dir') + 1], 'D:/diag_logs')
        self.assertNotIn('--save_ocr_images', cmd_basic)

        # 3. ENHANCED -> --log_level enhanced --log_dir <dir>
        enh_vals = copy.deepcopy(base_values)
        enh_vals['--save_ocr_logs'] = True
        enh_vals['--log_level'] = self.ns.LANG['log_level_enhanced']
        enh_vals['--log_dir'] = 'D:/example/OCR日志'
        args_enh, errors_enh = self.ns.get_processing_args(enh_vals, win)
        self.assertIsNone(errors_enh)
        self.assertEqual(args_enh['log_level'], 'enhanced')
        self.assertEqual(args_enh['log_dir'], 'D:/example/OCR日志')
        self.assertNotIn('save_ocr_images', args_enh)
        cmd_enh = self.ns.build_cli_command(args_enh)
        self.assertEqual(cmd_enh[cmd_enh.index('--log_level') + 1], 'enhanced')
        self.assertEqual(cmd_enh[cmd_enh.index('--log_dir') + 1], 'D:/example/OCR日志')
        self.assertNotIn('--save_ocr_images', cmd_enh)

    def test_language_switch_and_reset_defaults(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            old_cfg = self.ns.CONFIG_FILE
            self.ns.CONFIG_FILE = str(pathlib.Path(tmpdir) / 'cfg.ini')
            try:
                win = _FakeWindow(self.ns)
                self.ns.update_log_level_combo(win, 0)  # Basic
                self.assertEqual(win['--log_level'].value, self.ns.LANG['log_level_basic'])

                # Switch to Chinese and update GUI text: selection index 0 must stay Basic in Chinese
                self.ns.load_language('ch')
                self.ns.update_gui_text(win)
                self.assertEqual(win['--log_level'].value, self.ns.LANG['log_level_basic'])
                self.assertEqual(win['-LBL-LOG_RETENTION_NOTE-'].value, self.ns.LANG['lbl_log_retention_note'])

                # Reset --log_level to default -> localized Enhanced label
                self.ns.reset_settings_to_default(win, ['--log_level'])
                self.assertEqual(win['--log_level'].value, self.ns.LANG['log_level_enhanced'])
            finally:
                self.ns.CONFIG_FILE = old_cfg

    def test_restore_log_args_new_and_legacy_jobs(self) -> None:
        self.assertEqual(
            self.ns.restore_log_args({'log_level': 'off'}),
            {'--save_ocr_logs': False, '--log_level': 'enhanced', '--log_dir': ''},
        )
        self.assertEqual(
            self.ns.restore_log_args({'log_level': 'basic', 'log_dir': 'E:/logs'}),
            {'--save_ocr_logs': True, '--log_level': 'basic', '--log_dir': 'E:/logs'},
        )
        self.assertEqual(
            self.ns.restore_log_args({'save_ocr_images': True, 'ocr_images_output_dir': 'D:/old'}),
            {'--save_ocr_logs': True, '--log_level': 'enhanced', '--log_dir': 'D:/old'},
        )
        self.assertEqual(
            self.ns.restore_log_args({'save_ocr_images': False, 'ocr_images_output_dir': 'D:/old'}),
            {'--save_ocr_logs': False, '--log_level': 'enhanced', '--log_dir': 'D:/old'},
        )

    def test_all_15_language_files_valid_and_complete(self) -> None:
        found_files = sorted(LANGUAGES_DIR.glob('*.json'))
        self.assertEqual({p.stem for p in found_files}, EXPECTED_LANG_CODES)

        for path in found_files:
            with self.subTest(language=path.stem):
                data = json.loads(path.read_text(encoding='utf-8'))
                self.assertIsInstance(data, dict)
                for key in REQUIRED_LOG_LANG_KEYS:
                    self.assertIn(key, data, f"{path.name} missing key '{key}'")
                    self.assertIsInstance(data[key], str)
                    self.assertTrue(data[key].strip(), f"{path.name} empty value for '{key}'")

                self.assertNotEqual(data['log_level_basic'], data['log_level_enhanced'])
                self.assertIn('3', data['tip_save_ocr_logs'])
                self.assertIn('3', data['tip_log_level'])
                self.assertIn('3', data['lbl_log_retention_note'])
                self.assertIn('3', data['tip_log_retention_note'])


if __name__ == '__main__':
    unittest.main()
