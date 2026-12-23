"""Version and numerical contracts for the V-JEPA video encoder adapter."""
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch
from torch import nn

from starVLA.model.modules.world_model.vjepa_encoder_adapter import (
    VJEPAEncoderAdapter, VJEPA21VideoProcessor, load_vjepa_encoder,
)


class FakeEncoder(nn.Module):
    def __init__(self, family):
        super().__init__()
        self.weight = nn.Parameter(torch.zeros(1), requires_grad=False)
        fields = dict(model_type=family, patch_size=16, tubelet_size=2, hidden_size=1024)
        fields['crop_size' if family == 'vjepa21' else 'image_size'] = 384 if family == 'vjepa21' else 256
        self.config = SimpleNamespace(**fields)
        self.seen = None

    @property
    def device(self):
        return self.weight.device

    def get_vision_features(self, pixel_values_videos):
        self.seen = pixel_values_videos
        b = pixel_values_videos.shape[0]
        t = pixel_values_videos.shape[2 if self.config.model_type == 'vjepa21' else 1]
        n = (384 // 16) ** 2 if self.config.model_type == 'vjepa21' else (256 // 16) ** 2
        return torch.zeros(b, t // 2 * n, 1024)


def original_processor(videos, return_tensors):
    return {'pixel_values_videos': torch.as_tensor(videos).float().unsqueeze(0)}


class AdapterTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)

    def test_20_retains_original_processor_and_btchw_layout(self):
        encoder = FakeEncoder('vjepa2')
        processor = Mock(side_effect=original_processor)
        adapter = VJEPAEncoderAdapter(encoder, processor)
        videos = torch.arange(2 * 4 * 3 * 256 * 256).reshape(2, 4, 3, 256, 256) % 256
        result = adapter.encode(videos)
        torch.testing.assert_close(encoder.seen, videos.float())
        self.assertEqual(processor.call_count, 2)
        self.assertEqual(tuple(result.shape), (2, 512, 1024))
        self.assertEqual((adapter.image_size, adapter.patch_size, adapter.tubelet_size, adapter.hidden_size), (256, 16, 2, 1024))

    def test_21_bcthw_layout_and_time_channel_values(self):
        encoder = FakeEncoder('vjepa21')
        adapter = VJEPAEncoderAdapter(encoder)
        raw = torch.zeros(2, 4, 3, 384, 384)
        for t in range(4):
            for c in range(3):
                raw[:, t, c] = 20 * t + 60 * c
        result = adapter.encode(raw.numpy())
        self.assertEqual(tuple(encoder.seen.shape), (2, 3, 4, 384, 384))
        self.assertTrue(encoder.seen.is_contiguous())
        expected = (raw / 255 - torch.tensor([.485, .456, .406]).view(1, 1, 3, 1, 1)) / torch.tensor([.229, .224, .225]).view(1, 1, 3, 1, 1)
        torch.testing.assert_close(encoder.seen, expected.permute(0, 2, 1, 3, 4))
        self.assertEqual(tuple(result.shape), (2, 1152, 1024))
        self.assertTrue(torch.isfinite(result).all())
        self.assertFalse(encoder.training)

    def test_invalid_channel_layout_rank_or_empty_input_rejected(self):
        for family in ('vjepa2', 'vjepa21'):
            adapter = VJEPAEncoderAdapter(FakeEncoder(family), original_processor)
            for shape in ((2, 3, 4, 16, 16), (2, 4, 16, 16, 3), (4, 3, 16, 16), (0, 4, 3, 16, 16), (1, 0, 3, 16, 16)):
                with self.subTest(family=family, shape=shape), self.assertRaises(ValueError):
                    adapter.encode(torch.zeros(shape))

    def test_unknown_model_type_and_explicit_family_mismatch_rejected(self):
        with self.assertRaisesRegex(ValueError, 'model_type'):
            VJEPAEncoderAdapter(FakeEncoder('unknown'))
        with self.assertRaisesRegex(ValueError, 'encoder_family'):
            VJEPAEncoderAdapter(FakeEncoder('vjepa21'), encoder_family='vjepa2')

    def test_missing_resolution_and_wrong_21_architecture_rejected(self):
        encoder = FakeEncoder('vjepa21')
        del encoder.config.crop_size
        with self.assertRaisesRegex(ValueError, 'image_size.*crop_size'):
            VJEPAEncoderAdapter(encoder)
        for field, value in (('crop_size', 256), ('patch_size', 14), ('tubelet_size', 1), ('hidden_size', 768)):
            encoder = FakeEncoder('vjepa21')
            setattr(encoder.config, field, value)
            with self.subTest(field=field), self.assertRaises(ValueError):
                VJEPAEncoderAdapter(encoder)

    def test_adapter_does_not_duplicate_encoder_checkpoint_prefix(self):
        owner = nn.Module()
        owner.vj_encoder = FakeEncoder('vjepa21')
        owner.vj_encoder_adapter = VJEPAEncoderAdapter(owner.vj_encoder)
        self.assertEqual(set(owner.state_dict()), {'vj_encoder.weight'})
        self.assertEqual(list(owner.named_parameters())[0][0], 'vj_encoder.weight')

    def test_preprocessed_geometry_disables_20_resize_and_rejects_wrong_size(self):
        encoder = FakeEncoder('vjepa2')
        processor = Mock(side_effect=lambda videos, return_tensors, **kwargs: original_processor(videos, return_tensors))
        adapter = VJEPAEncoderAdapter(encoder, processor, geometry_preprocessed=True)
        adapter.preprocess(torch.zeros(1, 4, 3, 256, 256))
        self.assertIs(processor.call_args.kwargs['do_resize'], False)
        self.assertIs(processor.call_args.kwargs['do_center_crop'], False)
        with self.assertRaises(ValueError):
            adapter.preprocess(torch.zeros(1, 4, 3, 384, 384))

    def test_preprocessed_21_geometry_does_not_resize_again(self):
        adapter = VJEPAEncoderAdapter(FakeEncoder('vjepa21'), geometry_preprocessed=True)
        with patch('starVLA.model.modules.world_model.vjepa_encoder_adapter.F.interpolate') as interpolate:
            adapter.preprocess(torch.zeros(1, 4, 3, 384, 384))
            interpolate.assert_not_called()

    def test_encoder_loader_rejects_every_nonempty_loading_problem(self):
        encoder = FakeEncoder('vjepa21')
        clean = dict(missing_keys=[], unexpected_keys=[], mismatched_keys=[], error_msgs=[])
        with patch('transformers.AutoModel.from_pretrained', return_value=(encoder, clean)) as loader:
            self.assertIs(load_vjepa_encoder('/fake/model', trust_remote_code=True), encoder)
            self.assertTrue(loader.call_args.kwargs['output_loading_info'])
        for field in clean:
            with self.subTest(field=field):
                info = dict(clean, **{field: ['bad_parameter']})
                with patch('transformers.AutoModel.from_pretrained', return_value=(encoder, info)), self.assertRaises(ValueError):
                    load_vjepa_encoder('/fake/model')

    def test_20_requires_original_processor(self):
        with self.assertRaises(ValueError):
            VJEPAEncoderAdapter(FakeEncoder('vjepa2'))

    def test_processor_bad_output_layout_rejected(self):
        processor = lambda **kw: {'pixel_values_videos': torch.zeros(1, 3, 4, 256, 256)}
        adapter = VJEPAEncoderAdapter(FakeEncoder('vjepa2'), processor)
        with self.assertRaisesRegex(ValueError, 'processor'):
            adapter.encode(torch.zeros(1, 4, 3, 256, 256))


class ProcessorNumericsTest(unittest.TestCase):
    def test_imagenet_normalization_resize_and_raw_float_semantics(self):
        processor = VJEPA21VideoProcessor()
        for raw_value in (0, 1, 255):
            for dtype in (torch.uint8, torch.float32):
                with self.subTest(value=raw_value, dtype=dtype):
                    result = processor(torch.full((4, 3, 10, 12), raw_value, dtype=dtype))['pixel_values_videos']
                    expected = (torch.tensor(float(raw_value) / 255) - torch.tensor([.485, .456, .406])) / torch.tensor([.229, .224, .225])
                    self.assertEqual(tuple(result.shape), (1, 4, 3, 384, 384))
                    torch.testing.assert_close(result, expected.view(1, 1, 3, 1, 1).expand_as(result))
                    self.assertTrue(torch.isfinite(result).all())

    def test_out_of_range_and_nonfinite_raw_values_rejected(self):
        processor = VJEPA21VideoProcessor()
        for value in (-1., 256., float('nan'), float('inf')):
            with self.subTest(value=value), self.assertRaises(ValueError):
                processor(torch.full((4, 3, 2, 2), value))
        with self.assertRaises(ValueError):
            processor(torch.zeros(4, 3, 2, 2), return_tensors='np')


if __name__ == '__main__':
    unittest.main()
