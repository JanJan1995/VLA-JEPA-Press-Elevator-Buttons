#!/usr/bin/env python3
"""Compare pinned Meta encoder and the local HF port using identical weights.

Weights are mapped back from the HF checkpoint and strictly loaded into Meta's
independent implementation. This tests implementation parity, not provenance of
an independently downloaded original Meta checkpoint.
"""
import argparse,json,sys,hashlib
from pathlib import Path
import torch
import torch.nn.functional as F


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--official-source',type=Path,required=True)
    parser.add_argument('--encoder',type=Path,required=True)
    parser.add_argument('--device',default='cuda:0')
    parser.add_argument('--report',type=Path,required=True)
    parser.add_argument('--source-lock',type=Path,default=Path(__file__).resolve().parents[1]/'starVLA/config/pretrained/vjepa_sources.lock.json')
    args=parser.parse_args()
    lock=json.loads(args.source_lock.read_text())
    for relative,expected in lock['official_source_sha256'].items():
        actual=hashlib.sha256((args.official_source/relative).read_bytes()).hexdigest()
        if actual != expected:raise ValueError(f'Pinned official source mismatch: {relative}')
    sys.path.insert(0,str(args.official_source))
    sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
    from app.vjepa_2_1.models.vision_transformer import vit_large
    from starVLA.model.modules.world_model.vjepa_encoder_adapter import VJEPAEncoderAdapter,load_vjepa_encoder
    torch.set_num_threads(4)
    torch.manual_seed(42)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    hf=load_vjepa_encoder(str(args.encoder),trust_remote_code=True).eval().requires_grad_(False)
    official=vit_large(patch_size=16,img_size=(384,384),num_frames=64,tubelet_size=2,use_sdpa=True,
        use_silu=False,wide_silu=True,uniform_power=False,use_rope=True,img_temporal_dim_size=1,
        interpolate_rope=True,n_output_distillation=1)
    state=hf.encoder.state_dict()
    mapped={}
    for key,value in state.items():
        if any('.attention.'+part+'.' in key for part in ['query','key','value']):continue
        new=key.replace('embeddings.patch_embeddings_img.','patch_embed_img.').replace('embeddings.patch_embeddings.','patch_embed.').replace('embeddings.','').replace('layer.','blocks.').replace('.attention.proj.','.attn.proj.')
        mapped[new]=value
    for i in range(24):
        for suffix in ['weight','bias']:
            mapped[f'blocks.{i}.attn.qkv.{suffix}']=torch.cat([state[f'layer.{i}.attention.{part}.{suffix}'] for part in ['query','key','value']],dim=0)
    loaded=official.load_state_dict(mapped,strict=True)
    hf=hf.to(args.device);official=official.eval().requires_grad_(False).to(args.device)
    adapter=VJEPAEncoderAdapter(hf,geometry_preprocessed=True)
    report={'official_commit':lock['official_source_commit'], 'official_source_verified':True, 'weight_source':'same HF checkpoint inverse-mapped; not an independently downloaded Meta checkpoint',
            'strict_load':{'missing_keys':loaded.missing_keys,'unexpected_keys':loaded.unexpected_keys},
            'dtype':'float32','checks':[],'ok':True}
    for frames in [2,4]:
        raw=torch.randint(0,256,(1,frames,3,384,384),dtype=torch.uint8)
        x=adapter.preprocess(raw)
        with torch.no_grad():
            reference=official(x)
            port=hf.get_vision_features(pixel_values_videos=x)
            adapted=adapter.encode(raw)
        delta=(reference-port).float()
        cosine=F.cosine_similarity(reference.float(),port.float(),dim=-1)
        row={'frames':frames,'shape':list(port.shape),'max_abs_error':float(delta.abs().max()),
             'mean_abs_error':float(delta.abs().mean()),'min_token_cosine':float(cosine.min()),
             'mean_token_cosine':float(cosine.mean()),'adapter_vs_hf_max_abs_error':float((adapted-port).abs().max())}
        row['passed']=row['min_token_cosine']>0.99999 and row['max_abs_error']<0.002 and row['adapter_vs_hf_max_abs_error']==0
        report['checks'].append(row);report['ok'] &= row['passed']
    report['official_source_sha256']={str(p.relative_to(args.official_source)):hashlib.sha256(p.read_bytes()).hexdigest() for p in (args.official_source/'app/vjepa_2_1/models').rglob('*.py')}
    args.report.parent.mkdir(parents=True,exist_ok=True);args.report.write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report,indent=2));return 0 if report['ok'] else 1

if __name__=='__main__':raise SystemExit(main())
