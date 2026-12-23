"""One RGB geometry path and the real Qwen3-VL processor patch/token contract."""
import contextlib
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch
from PIL import Image
from torch import nn
from omegaconf import OmegaConf

from starVLA.dataloader.lerobot_v3_datasets import VLAJEPALeRobotDataset, _current_qwen_image, _video_to_uint8_thwc
from starVLA.model.modules.image_geometry import rgb_geometry, transform_pil_image
from starVLA.model.modules.vlm.QWen3 import _QWen3_VL_Interface
from test_subtask_model_contract import model_shell


def source_image():
    image = np.full((480, 640, 3), [50, 100, 150], dtype=np.uint8)
    image[:120, :160] = [200, 100, 50]
    image[-120:, -160:] = [20, 220, 90]
    return image


class GeometryContractTest(unittest.TestCase):
    def test_640x480_letterbox_preserves_full_view_with_48_pixel_top_bottom_bands(self):
        actual = rgb_geometry(source_image(), 384, 'letterbox')
        self.assertEqual(actual.shape, (384, 384, 3))
        self.assertEqual(actual.dtype, np.uint8)
        self.assertFalse(actual[:48].any())
        self.assertFalse(actual[336:].any())
        self.assertTrue((actual[48:336].sum(axis=-1) > 0).all())
        np.testing.assert_array_equal(actual[48, 0], [200, 100, 50])
        np.testing.assert_array_equal(actual[335, 383], [20, 220, 90])
        np.testing.assert_array_equal(actual[180, 180], [50, 100, 150])

    def test_dataset_current_video_and_actual_predict_action_have_identical_pixels(self):
        raw = source_image()
        frames = torch.from_numpy(raw).permute(2, 0, 1).unsqueeze(0).repeat(4, 1, 1, 1)
        sample = {'up': frames, 'wrist': frames, 'up_is_pad': torch.zeros(4, dtype=torch.bool),
                  'wrist_is_pad': torch.zeros(4, dtype=torch.bool), 'state': torch.zeros(1, 9),
                  'action': torch.zeros(7, 9), 'action_is_pad': torch.zeros(7, dtype=torch.bool),
                  'task': 'Press', 'episode_index': 0, 'frame_index': 0}
        metadata = SimpleNamespace(fps=30, total_episodes=1, total_frames=100,
                                   episodes=[{'dataset_from_index': 0, 'dataset_to_index': 100}],
                                   features={'state': {'shape': [9]}, 'action': {'shape': [9]}},
                                   stats={key: {'min': [-1.] * 9, 'max': [1.] * 9} for key in ('state', 'action')})
        class Source:
            def __getitem__(self, index):
                return sample
        dataset = VLAJEPALeRobotDataset(Source(), metadata, ['up', 'wrist'], 'state', 'action',
                                        image_size=384, video_size=384, normalized_arm_dims=0,
                                        required_future_steps=19, require_full_horizon=False,
                                        action_horizon=7, action_start_offset=1, video_offsets=[0, 6, 12, 18],
                                        image_geometry_policy='letterbox', video_geometry_policy='letterbox')
        result = dataset[0]
        model = model_shell()
        model.config.datasets.vla_data.resolution_size = 384
        model.config.datasets.vla_data.image_geometry_policy = 'letterbox'
        captured = []
        original = model.qwen_vl_interface.build_qwenvl_inputs
        def capture(*args, **kwargs):
            captured.extend(kwargs['images'][0])
            return original(*args, **kwargs)
        with patch.object(model.qwen_vl_interface, 'build_qwenvl_inputs', side_effect=capture):
            model.predict_action([[Image.fromarray(raw), Image.fromarray(raw)]], ['Press'])
        for view in range(2):
            np.testing.assert_array_equal(np.asarray(result['image'][view]), result['video'][view, 0])
            np.testing.assert_array_equal(np.asarray(captured[view]), result['video'][view, 0])

    def test_uint8_and_decoded_float_inputs_match_and_reapplying_square_is_identity(self):
        raw = source_image()
        tensor = torch.from_numpy(raw).permute(2, 0, 1)
        uint8 = _video_to_uint8_thwc(tensor.unsqueeze(0), 384, 'letterbox')[0]
        decoded = _video_to_uint8_thwc(tensor.float().unsqueeze(0) / 255, 384, 'letterbox')[0]
        np.testing.assert_array_equal(uint8, decoded)
        np.testing.assert_array_equal(np.asarray(_current_qwen_image(tensor, 384, 'letterbox')), decoded)
        np.testing.assert_array_equal(rgb_geometry(decoded, 384, 'letterbox'), decoded)

    def test_legacy_inference_resolution_and_square_warp_fallback_remain_available(self):
        model = model_shell()
        model.config.datasets.vla_data.image_size = 192
        captures = []
        original = model.qwen_vl_interface.build_qwenvl_inputs
        def capture(*args, **kwargs):
            captures.append(kwargs['images'][0][0])
            return original(*args, **kwargs)
        image = Image.fromarray(source_image())
        with patch.object(model.qwen_vl_interface, 'build_qwenvl_inputs', side_effect=capture):
            model.predict_action([[image]], ['Press'])
        self.assertEqual(captures[0].size, (192, 192))
        self.assertTrue(np.asarray(captures[0])[0].any())
        np.testing.assert_array_equal(np.asarray(captures[0]), np.asarray(image.resize((192, 192), Image.Resampling.BICUBIC)))


class RealQwenProcessorTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from transformers import AutoProcessor
        path = Path('/home/chenzijian/model_zoos/Qwen3-VL-2B-Instruct')
        if not path.is_dir():
            raise unittest.SkipTest('Local Qwen processor assets unavailable; run on the model server')
        cls.processor = AutoProcessor.from_pretrained(path, local_files_only=True)

    def wrapper(self, expected=384):
        wrapper = _QWen3_VL_Interface.__new__(_QWen3_VL_Interface)
        nn.Module.__init__(wrapper)
        wrapper.processor = self.processor
        wrapper.model = SimpleNamespace(device=torch.device('cpu'))
        cfg = {'framework': {'qwenvl': {}}, 'datasets': {'vla_data': {}}}
        if expected is not None:
            cfg['framework']['qwenvl']['expected_image_size'] = expected
        wrapper.config = OmegaConf.create(cfg)
        return wrapper

    def test_real_processor_keeps_24x24_grid_and_144_tokens_per_image_without_resize(self):
        wrapper = self.wrapper()
        image = transform_pil_image(Image.fromarray(source_image()), 384, 'letterbox')
        processor = self.processor.image_processor
        no_resize = patch.object(processor, 'resize', side_effect=AssertionError('Unexpected second resize')) if hasattr(processor, 'resize') else contextlib.nullcontext()
        with no_resize:
            inputs = wrapper.build_qwenvl_inputs([[image, image]], ['Press button'])
        self.assertEqual(inputs['image_grid_thw'].tolist(), [[1, 24, 24], [1, 24, 24]])
        self.assertEqual(inputs['pixel_values'].shape[0], 2 * 576)
        image_token = self.processor.tokenizer.convert_tokens_to_ids('<|image_pad|>')
        self.assertEqual(int((inputs['input_ids'] == image_token).sum()), 2 * 144)

    def test_expected_resolution_rejects_non_square_and_fallback_accepts_legacy_input(self):
        image = Image.fromarray(source_image())
        with self.assertRaises(ValueError):
            self.wrapper().build_qwenvl_inputs([[image]], ['Press button'])
        inputs = self.wrapper(expected=None).build_qwenvl_inputs([[image.resize((224, 224))]], ['Press button'])
        self.assertIn('image_grid_thw', inputs)


if __name__ == '__main__':
    unittest.main()
