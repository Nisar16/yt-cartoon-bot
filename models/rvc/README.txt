Put an RVC v2 speaker model here.

Default installed:
  models/rvc/vctk_p226/Mp226.pth
  (VCTK open-dataset speaker p226 — Apache-2.0 sample from Nekochu/RVC-VCTK_Voice-sample)

Assets:
  models/rvc/assets/hubert/hubert_base.pt
  models/rvc/assets/rmvpe/rmvpe.pt

Optional quality boost: download the matching .index next to the .pth

Env:
  VOICE_USE_RVC=true
  VOICE_ENGINE=auto
  VOICE_RVC_MODEL=vctk_p226/Mp226.pth
