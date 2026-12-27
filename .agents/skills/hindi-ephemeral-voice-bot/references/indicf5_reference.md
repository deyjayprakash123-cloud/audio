# Official AI4Bharat IndicF5 GitHub Reference
- GitHub Repository: https://github.com/AI4Bharat/IndicF5
- Install Command: `pip install git+https://github.com/AI4Bharat/IndicF5.git`
- Hugging Face Model ID: `ai4bharat/IndicF5`

```python
from transformers import AutoModel
import numpy as np
import soundfile as sf

model = AutoModel.from_pretrained("ai4bharat/IndicF5", trust_remote_code=True)
audio = model("नमस्ते! आज का मौसम बहुत सुहावना है।", ref_audio_path="ref_24k.wav", ref_text="यह मेरी आवाज़ का नमूना है।")
if audio.dtype == np.int16:
    audio = audio.astype(np.float32) / 32768.0
sf.write("output.wav", np.array(audio, dtype=np.float32), samplerate=24000)
```
