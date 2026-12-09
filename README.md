# Arabic YT Transcriber



**أسرع تثبيت يعمل:** تثبّت ffmpeg على النظام، ثم تنشئ بيئة افتراضية وتثبّت الإضافات الخاصة بالتفريغ. لا تحتاج إلى `[dev]` أو الإضافات الأخرى إلا إذا احتجتها.

### المتطلبات الأساسية

ffmpeg غير موجود ضمن حزم Python، لذا يجب تثبيته على النظام:

```bash
# Ubuntu / Debian
sudo apt install ffmpeg

# macOS
brew install ffmpeg

# Windows
winget install ffmpeg
```

### خطوات التثبيت

```bash
git clone https://github.com/YOUR_USER/arabic-yt-transcriber.git
cd arabic-yt-transcriber

python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate

pip install -e ".[ingest,audio,asr,export]"
ytt --help                         # تحقّق من التثبيت
```

### الإضافات الاختيارية

| الإضافة | متى تحتاجها |
|---|---|
| `dev` | لتشغيل الاختبارات (`pytest`) وتطوير الكود |
| `eval` | لقياس الدقة (WER/CER) عبر `ytt eval run` |
| `train` | للضبط الدقيق على GPU فقط، وتحتاج torch وtransformers وpeft |
| `service` | لتشغيل الخدمة التجارية والـ API |

مثال لتثبيت أكثر من إضافة في أمر واحد:

```bash
pip install -e ".[ingest,audio,asr,export,eval,dev]"
```



### ملاحظات مهمة

- **للاختبار السريع بدون torch:** استخدم محلّل VAD بالطاقة بدل النموذج الافتراضي: `ytt prepare lecture.mp3 --vad energy`.
- **بدون GPU محلي:** افتح `notebooks/00_setup_colab.ipynb` على Colab، فهو يتولى التثبيت بالكامل.
- **تمييز المتحدثين (`--diarize`):** يحتاج `pip install pyannote.audio` وقبول شروط النموذج على Hugging Face ومتغيّر البيئة `HF_TOKEN`.





---------------------------------------------------------------------------------------------------------------------------------------------------------




نظام تفريغ صوتي عربي احترافي (فصحى + لهجات) من يوتيوب، مبني على أدوات مفتوحة المصدر.

> **الحالة:** قيد البناء — الخطوة 8 من 10 (محرر المراجعة وحلقة التغذية الراجعة).

## الفكرة

```
YouTube → صوت → VAD → تحديد اللهجة → ASR مناسب → تطبيع/تصحيح آمن → درجة ثقة → تصدير → مراجعة بشرية → بيانات تدريب
```

كل محرك ASR يُسجَّل عبر واجهة موحدة (`ASRBackend`)، فتستبدل النماذج دون تغيير بقية الأنبوب.

## التثبيت

```bash
git clone https://github.com/YOUR_USER/arabic-yt-transcriber.git
cd arabic-yt-transcriber
pip install -e ".[dev]"
pytest
```

على Colab: افتح `notebooks/00_setup_colab.ipynb`.

## البدء السريع (الخطوة 5): من رابط إلى ملفات جاهزة

```bash
pip install -e ".[ingest,audio,asr,export]"      # + ffmpeg على النظام
ytt transcribe "https://www.youtube.com/watch?v=..." --formats srt,docx,txt
ytt transcribe lecture.mp3 --model large-v3-turbo --mode clean --glossary my_glossary.yaml
ytt export data/work/<المعرّف>/transcript.json --formats vtt,docx     # إعادة تصدير بلا إعادة تفريغ
```

```python
from transcriber import load_config
from transcriber.pipeline import run_pipeline
res = run_pipeline(url_or_path, load_config())
print(res.files)          # {'srt': Path(...), 'txt': ..., 'json': ...}
```

- **قابل للاستئناف:** مجلد العمل `data/work/<معرّف المصدر>` يحفظ الصوت المحضَّر ونتيجة كل مقطع؛ إعادة التشغيل لا تعيد التحميل ولا التفريغ. تغيير إعدادات الصوت/VAD يُبطل الاستئناف تلقائياً (`--force` للإعادة يدوياً).
- **المخرجات:** `transcript_raw.json` (مخرج ASR الخام، للتقييم والتدريب) و`transcript.json` (بعد المعالجة، مصدر محرر المراجعة).
- **SRT/VTT:** تقسيم بحسب الأحرف (42×سطرين) والمدة (≤7ث) وعلامات الترقيم، وفجوات الصمت، وحد أدنى لزمن العرض دون تداخل، وعلامة RLM لكل سطر عربي (`export.rtl_marks`).
- **DOCX:** اتجاه RTL كامل وتظليل أصفر للمقاطع المشكوك فيها (`export.highlight_review`).
- **TXT:** فقرات تتقسم عند الصمت (`paragraph_gap_s`) أو تغيّر المتحدث، مع طوابع زمنية اختيارية.

## الاستخدام (الخطوة 2)

```bash
pip install -e ".[ingest,audio]"      # + ffmpeg على النظام
ytt prepare "https://www.youtube.com/watch?v=..."          # أو مسار ملف محلي
ytt prepare lecture.mp3 --vad energy                        # بلا torch (للاختبار فقط)
```

الناتج في `data/work/`: `audio_16k.wav` و`chunks/chunk_XXXXX.wav` و`manifest.json` (حدود المقاطع والميتاداتا).

```python
from transcriber import load_config
from transcriber.audio.prepare import prepare_audio
prepared = prepare_audio(url_or_path, load_config())
```

## التفريغ (الخطوة 3)

```python
from transcriber import load_config
from transcriber.audio.prepare import prepare_audio
from transcriber.asr import transcribe_prepared

cfg = load_config()
prepared = prepare_audio(url_or_path, cfg, workdir="work")
transcript = transcribe_prepared(prepared, cfg, cache_dir="work/asr_cache")
```

- **اللغة:** تصويت على أطول 3 مقاطع (بدل اكتشاف لكل مقطع قصير فيخطئ).
- **Prompt:** يُبنى من عنوان الفيديو وفصوله ووسومه (`asr.use_metadata_prompt`)؛ قارن أثره في benchmark الخطوة 6.
- **فلتر الهلوسة:** يُسقط الصمت المهلوس وحلقات التكرار، ويُعلِّم العبارات المعروفة (مثل «ترجمة نانسي قنقر») للمراجعة.
- **استئناف:** نتائج كل مقطع تُحفظ في `cache_dir`؛ انقطاع Colab لا يضيّع ما اكتمل.
- **نموذج مضبوط (fine-tuned):** faster-whisper يحتاج صيغة CTranslate2؛ حوّل نماذج Hugging Face بـ `ct2-transformers-converter` ثم مرّر المسار في `asr.model`.
- **WhisperX:** `asr.backend: whisperx` (تجريبي، لم يُختبر على GPU بعد).

## ما بعد المعالجة (الخطوة 4)

```python
from transcriber.postprocess import postprocess_transcript
clean = postprocess_transcript(transcript, cfg)     # لا يعدّل الأصل
```

الترتيب: سياسة الكتابة ← القاموس ← علامات الثقة ← تصحيح LLM (اختياري).

**سياسة الكتابة** (`writing_policy`):
- `verbatim` يُبقي كل شيء؛ `keep_fillers: false` يحذف أصوات التردد فقط (امم، ااا) دون «يعني» أو «اه» لأنها كلمات ذات معنى.
- `clean` يحذف الحشو ويختزل التلعثم (≥3 تكرارات، أو تكرار قصير) دون المساس بالتوكيد مثل «جميل جميل».
- `digits`: `western` أو `arabic_indic` (تحويل الأرقام إلى كلمات غير مدعوم).
- `latin_words: arabize` يستبدل فقط ما ورد في `latin_map` بالقاموس؛ لا تعريب آلي.

**القاموس:** يُبنى تلقائياً من عنوان الفيديو وفصوله ووسومه + ملف YAML اختياري:

```yaml
terms: ["الشاطبي", "الأربعين النووية"]
replacements: {"اب ن تيميه": "ابن تيمية"}   # استبدال صريح دائم
latin_map: {Zoom: زوم}
```

- فرق إملائي فقط (ة/ه، أ/ا) ← يُصحَّح دائماً.
- تقارب صوتي ← فقط عند ثقة كلمة منخفضة، ولا يُعدّ تصريفاً (الحديث/الحديثة)، ويُعلَّم للمراجعة.
- كل تعديل في `seg.meta["corrections"]` والنص الأصلي في `meta["original_text"]`.

**تصحيح LLM** (`postprocess.llm_correction: true`): أي نموذج مفتوح خلف واجهة OpenAI-compatible، مثلاً:
`vllm serve Qwen/Qwen2.5-14B-Instruct` ثم `llm.base_url: http://localhost:8000/v1`.
لا يرى إلا المقاطع منخفضة الثقة، ويُخرج تعديلات (قبل/بعد) تُرفض إن حذفت أو ترجمت أو تجاوزت `llm_max_edit_ratio`. **أبقِه معطّلاً حتى تقيس أثره على المجموعة الذهبية (الخطوة 6).**

## التقييم (الخطوة 6)

```bash
pip install -e ".[eval]"
ytt eval run --dataset eval/datasets/sample --variants eval/variants.yaml --from-raw   # سريع، بلا GPU
ytt eval run --dataset my_golden --variants eval/variants_full.yaml --save-raw        # قياس حقيقي (GPU)
ytt eval run ... --check eval/baseline.json     # يفشل (رمز 3) عند تراجع WER؛ يعمل في CI
```

يكتب `report.json` و`report.md`: WER/CER مجمَّع مع فاصل ثقة bootstrap، وتفصيل لكل لهجة وجودة صوت،
ومقارنة مقترنة بين المتغيّرات بحكم إحصائي (تحسّن حقيقي أم ضجيج)، وكفاءة قائمة المراجعة، وأكثر الاستبدالات
تكراراً. التفاصيل وطريقة بناء المجموعة الذهبية في [`eval/README.md`](eval/README.md).

## اللهجات والمتحدثون (الخطوة 7)

```bash
ytt transcribe lecture.mp3 --route                 # يختار نموذج ASR حسب لهجة الفيديو
ytt transcribe lecture.mp3 --route --force-dialect ma     # تجاوز يدوي
ytt transcribe meeting.mp4 --diarize --min-speakers 2     # تمييز المتحدثين (pyannote + HF_TOKEN)
ytt dialect identify "واش بغيتي نمشيو دابا"       # لهجة نص مباشرة
ytt dialect train --dataset my_golden --out dialect_ngram.json   # مدرِّب n-gram من بياناتك
ytt eval dialect --dataset my_golden --text raw    # دقة المحدِّد على مخرج ASR الفعلي
```

**التوجيه (Router)** — `asr/routing.py`:
- القرار **واحد لكل فيديو** لا لكل مقطع: تُفرَّغ أطول 3 مقاطع (probe) بالنموذج الافتراضي، تُحدَّد اللهجة من نصها،
  ثم يُفرَّغ الفيديو بالنموذج المسجَّل لها في `configs/dialects.yaml`. لهجة الفيديو نادراً ما تتبدل، ومقطع قصير
  لا يكفي لحكم موثوق، والتبديل بين نماذج داخل فيديو واحد يفسد اتساق الإملاء.
- إن لم يختلف النموذج فلا إعادة تفريغ (نتائج الـ probe تُستعمل). الثقة المنخفضة أو الأدلة غير الكافية ← المسار الافتراضي.
- القرار يُخزَّن مع بصمة (المعجم/النموذج المدرَّب/العتبات)، فتغيّر أي منها يُبطله. وكاش ASR مفصول بحسب النموذج الفعلي.
- كل مقطع يُوسَم بلهجته (`seg.dialect`) للمراجعة والتقييم، ولا يغيّر هذا النموذج المستخدم.
- **التوجيه بلا أثر حتى تضع نماذج مختلفة فعلاً في `dialects.yaml`** (كلها `large-v3` الآن). يحذّرك الكود إن فعّلته
  دون ذلك. لا تفعّله قبل أن يُثبت benchmark أن نموذجاً بعينه يتفوق على لهجة بعينها (`eval/variants_full.yaml: routed`).

**محدِّدا اللهجة** — `ytt eval dialect` يقيسهما على مجموعتك:
- `lexicon` (الافتراضي): معجم علامات شفاف بلا تدريب. يمتنع عن الحكم (`insufficient_evidence`) بدل التخمين،
  ولا يحكم بلهجة إلا بدليلين مستقلين على الأقل. ضعفه الرئيسي: Whisper يميل لتفصيح الإملاء فتضعف العلامات.
- `ngram`: مصنِّف مدرَّب على مراجع مجموعتك (`routing.identifier: ngram`, `routing.model_path`). دقته تُقاس
  بـ leave-one-item-out. **لا تقِس WER الـ Router على ملفات دُرِّب عليها المحدِّد** (تسرّب).
- افصل دائماً بين دقة المحدِّد على `--text reference` (سقف مثالي) و`--text raw` (ما يراه الـ Router فعلاً).

**تمييز المتحدثين** — `diarize/`: pyannote (يتطلب `pip install pyannote.audio`، وقبول شروط النموذج على Hugging Face،
و`HF_TOKEN`). يُسنَد المتحدث على مستوى **الكلمة** بأكبر تداخل زمني، مع تنعيم يمنع الوميض (A-B-A)، ويُقسَّم
المقطع عند تغيّر المتحدث. التسميات «المتحدث 1، 2...» بترتيب الظهور. تُخزَّن الأدوار في `diarization.json`.
في الترجمة: `export.subtitle_speakers: true` يضيف البادئة عند تغيّر المتحدث فقط. لم يُقَس DER (خطأ التمييز)
بعد: يحتاج مرجع RTTM بتوقيت المتحدثين، وهو غير موجود في المجموعة الذهبية الحالية.

## محرر المراجعة وحلقة التغذية الراجعة (الخطوة 8)

```bash
ytt transcribe lecture.mp3                          # ينتج data/work/<معرّف>/
ytt review start data/work/<معرّف> --reviewer سارة   # يفتح الواجهة (المنفذ 7860)
ytt review stats data/work/*                        # تقدير WER الحقيقي + زمن المراجعة
ytt review calibrate data/work/* --budget 0.3       # عتبات تعليم مُعايَرة من تصحيحاتك
ytt review export data/work/* --out train_ds --exclude-golden my_golden   # بيانات للتدريب
ytt review finalize data/work/<معرّف> --formats srt,docx                  # النسخة المراجَعة
```

**الواجهة:** تعرض الصوت (مع سياق 0.3ث حول المقطع)، والكلمات بتظليل حسب الثقة (أحمر < 0.4، برتقالي < 0.6)،
ومخرج ASR الخام بجانب النص القابل للتحرير (RTL). «صحيح» يقبل النص كما هو، «حفظ» يسجّل تصحيحك.
الحفظ بعد كل ضغطة (ذرّي) والاستئناف تلقائي، وزمن كل مقطع يُسجَّل (حد أقصى 5 دقائق للمقطع).

**عيّنة التدقيق العشوائية — لماذا هي أهم قرار هنا:** يراجع المراجع المقاطع المعلَّمة **و**عيّنة عشوائية
(`review.audit_rate`، 10%) من غير المعلَّمة دون أن يعرف أيها. لو راجع المعلَّم وحده لما عرفنا أبداً كم خطأً فاتته
العلامات. كل مقطع مدقَّق يمثّل `n_unflagged/k` مقطعاً (وزنه)، وهذا يتيح:
1. **WER الإنتاج الحقيقي** بلا انحياز (`estimated_wer`)؛ مراجعة المعلَّم وحده تبالغ فيه (في اختبار: 20% مقابل 4%).
2. **معايرة العتبات:** `ytt review calibrate` يجرّب شبكة قواعد على نفس `confidence_rule` التي يطبّقها الأنبوب،
   ويختار أعلى نسبة أخطاء ملتقَطة ضمن ميزانية جهد، مع تحقق متقاطع بطيّتين (`heldout_error_recall`) لكشف فرط التلاؤم.
   يطبع `config_overrides` جاهزة للصق في إعداداتك.
   **شروط الاعتماد:** ≥30 مقطعاً مراجَعاً، ≥10 فيها أخطاء، ≥10 من التدقيق؛ وإلا يحذّرك.

**تصدير بيانات التدريب** (`audiofolder` من Hugging Face: `load_dataset("audiofolder", data_dir="train_ds")`):
- مقاطع **المراجَعة فقط** (مصحَّحة أو مقبولة)، بمدة 1–30ث، بلا تكرار.
- الانقسام تدريب/تحقق **بحسب الفيديو** لا المقطع (مقاطع فيديو واحد متشابهة؛ الخلط يسرّب).
- `--exclude-golden`: تُستبعد فيديوهات المجموعة الذهبية. ⚠ ملف نُسخ وأُعيدت تسميته يفلت من الكشف؛ مرّر `--exclude-key`.
- تُسجَّل سياسة الكتابة لكل مقطع ويُحذَّر من خلط `verbatim` و`clean`.
- الحالة محفوظة بجانب بصمة `transcript.json`: إن أُعيد توليده بعد بدء المراجعة تُرفض الحالة القديمة بدل دمجها خطأً.

**حدود:** مراجع واحد محلياً؛ واجهة مراجعة متعددة المستخدمين لم تُبنَ (الخدمة تُرجع نتائج جاهزة، والمراجعة محلية
عبر `ytt review`؛ المنطق في `ReviewSession` بلا اعتماد على Gradio فيمكن بناؤها فوقه). رابط `--share` علني لكل من يملكه: لا تستخدمه
مع صوت العملاء. المعايرة تتأثر بجودة تصحيحاتك؛ مرجِعان على عيّنة صغيرة يكشفان اتساقك (انظر `eval/README.md`).

## الضبط الدقيق للدارجة (الخطوة 9)

```bash
pip install -e ".[train]"                                      # GPU: torch/transformers/peft
ytt train check-data --data train_ds --golden golden/          # قبل أي ساعة GPU
ytt train smoke                                                # LoRA + الدمج على نموذج عشوائي صغير
ytt train run --config configs/train/darija_lora.yaml --data train_ds --golden golden/
ytt train convert --adapter models/whisper-darija-lora/best_adapter --base openai/whisper-large-v3-turbo --out models/darija-ct2
ytt train register --dialect ma --model models/darija-ct2 --variants-out variants_ma_ft.yaml
ytt eval run --dataset golden --variants variants_ma_ft.yaml --save-raw
ytt train gate --report reports/report.json --variant ma_ft_routed --dialect ma   # promote | reject | inconclusive
```

- **البوابة هي الحَكَم:** تحسّن مميَّز على لهجتك (≥2 نقطة، فاصل ثقة مقترن لا يشمل الصفر، ≥5 ملفات) **وبلا
  تراجع** على بقية اللهجات؛ تكشف «النسيان الكارثي» (نموذج دارجة ينسى الفصحى). `inconclusive` يعني: زد
  ملفات المجموعة الذهبية، لا تخمّن.
- **حمايات:** رفض التسرّب من المجموعة الذهبية وبين التدريب والتحقق، وأفضل adapter بأقل WER تحقق مع إيقاف
  مبكر واستئناف بعد انقطاع Colab، وفحص دمج LoRA (يجب ألا يغيّر المخرجات) قبل التحويل.
- **⚠ `run_finetune` لم يُشغَّل على GPU في بيئة التطوير.** كل ما حوله مختبَر، وتكامله مع transformers/peft
  يغطيه `ytt train smoke` وworkflow `train-smoke`. شغّل تجربة `--max-steps 50` قبل التدريب الكامل.
- التفاصيل وما لا نعرفه (عدد الساعات الكافي، الذاكرة، التراخيص): [`training/README.md`](training/README.md).

## الخدمة التجارية (الخطوة 10)

```bash
pip install -e ".[service]"                               # أو docker compose up -d --build
ytt service init --settings service.yaml
ytt service create-user --name admin --admin --unlimited  # يطبع مفتاح API مرة واحدة
ytt service serve --host 127.0.0.1 --port 8000            # الـ API
ytt service worker                                        # عامل واحد لكل GPU
curl -H "Authorization: Bearer $KEY" -F file=@lecture.mp3 -F formats=srt,docx http://127.0.0.1:8000/v1/jobs
ytt licenses --project --extras service,ingest,audio,asr,export   # تدقيق تراخيص ما يُشحن
```

- **رفع ملفات فقط، لا روابط يوتيوب** (حقل `url` يُرفض): الخيار الأسلم قانونياً. انظر [`docs/LEGAL.md`](docs/LEGAL.md).
- **حصص وحماية من السباق:** حد شهري بالدقائق (يحجز المهام الجارية)، وحد لطول الملف وللمهام المتزامنة،
  داخل معاملة واحدة؛ مختبَر بـ 8 خيوط تتنافس على الحصة نفسها (ينجح 3 بالضبط من 8).
- **طابور موثوق:** عدالة بين المستخدمين، إيجار (lease) ونبضات، استرجاع مهام العامل الميت، إعادة محاولة للفشل
  العابر دون الفشل بسبب المدخل، وفوترة بالمدة الفعلية عند النجاح فقط ولا تتكرر عند إعادة المحاولة.
- **الخصوصية:** الصوت يُحذف بعد المعالجة، والنتائج بعد `retention_hours`، وصوت التدريب لا يُحفظ إلا بموافقة
  صريحة (`training_consent` معطّل افتراضياً).
- **الأمان:** مفاتيح مجزَّأة، عزل بين المستخدمين (404 لا 403)، تنقية أسماء الملفات، حد حجم قبل التحليل،
  أخطاء بلا مسارات خادم، حماية CSV من حقن الصيغ.
- **التوثيق:** [`docs/API.md`](docs/API.md) (المرجع) · [`docs/DEPLOYMENT.md`](docs/DEPLOYMENT.md) (النشر والتشغيل
  والتوسع) · [`docs/LEGAL.md`](docs/LEGAL.md) (القانوني والخصوصية والتراخيص).

> **قرار معماري يخالف الخطة الأولى (Celery/Redis):** الطابور على **SQLite (WAL)**. لا يحتاج خادماً إضافياً، ويكفي
> جهاز GPU واحداً (واقع نسختك الأولى)، وأمكنني اختباره كاملاً (سباقات، موت عامل، فقدان ملكية). مسار الترقية
> إلى Postgres + object storage موصوف في `docs/DEPLOYMENT.md` وتغييره موضعي.
>
> **غير مبني:** الدفع والفوترة (الاستهلاك مسجَّل وقابل للتصدير CSV)، واجهة ويب للعميل، webhooks، منظمات
> متعددة المستخدمين، أدوات GDPR، ومقاييس Prometheus. **Docker لم يُبنَ في بيئة التطوير** (لا docker فيها).

## الإعدادات

`configs/default.yaml` هو المرجع. يمكن تجاوز أي قيمة بملف مخصص:

```python
from transcriber import load_config
cfg = load_config("my.yaml", overrides={"asr": {"model": "large-v3-turbo"}})
```

أهم قرار منتج هو `writing_policy`: **verbatim** (طبق الأصل) أو **clean** (حذف الحشو).

## أول تشغيل حقيقي: ماذا تفعل الآن

كل الخطوات العشر مبنية ومختبَرة، لكن **لم يُجرَّب شيء على صوت عربي حقيقي ولا نموذج Whisper حقيقي** (بيئة التطوير بلا
GPU ولا torch ولا docker). فالترتيب العملي بالأهمية:

1. **جرّب الأنبوب** على 3–5 فيديوهات تعرف محتواها (Colab T4): `notebooks/04_end_to_end.ipynb`. افتح الـ SRT مع الفيديو
   وانظر التزامن والأخطاء. أي خلل في التقطيع/الأزمنة/الهلوسة يظهر هنا أولاً.
2. **ابنِ المجموعة الذهبية** (ساعة لكل لهجة تبيعها للبداية) واتبع `eval/README.md`، ثم `ytt eval run`. هذه أول أرقام
   دقة حقيقية، وعليها تُبنى كل القرارات التالية.
3. **راجع وصحّح** بالمحرر (`ytt review start`) ثم `ytt review stats` للدقة الحقيقية وعيّنة التدقيق، و`calibrate` لعتبات
   التعليم. (النتائج الاصطناعية في الاختبارات لا تدل على شيء.)
4. **قرّر الضبط الدقيق** فقط بعد أن يُظهر القياس أين الضعف (`training/README.md`)؛ والبوابة `ytt train gate` هي الحَكَم.
5. **قبل البيع:** `docs/LEGAL.md` مع محامٍ (قانون 09-08 وCNDP، موافقة التدريب، تراخيص أوزان النماذج)، وابنِ صور Docker
   واختبرها (`docs/DEPLOYMENT.md`)، وقِس سرعة المعالجة على GPU لتخطيط الطاقة.

**فحوص ينبغي أن تشغّلها أولاً على جهازك** (تغطي ما لم أستطع تشغيله): `pytest`، و`ytt train smoke` (يحتاج `.[train]`)،
وworkflow `train-smoke` على GitHub، و`ytt licenses --project`.

## خارطة الطريق

| # | الخطوة | الحالة |
|---|---|---|
| 1 | الهيكل: الأنواع، الإعدادات، واجهة ASR، CI | ✅ |
| 2 | الاستيراد والصوت وVAD والتقطيع | ✅ |
| 3 | محركات ASR (faster-whisper / WhisperX) | ✅ |
| 4 | التطبيع والقاموس والتصحيح الآمن والثقة | ✅ |
| 5 | المُصدِّرات والأنبوب الكامل وCLI | ✅ |
| 6 | التقييم والـ benchmark | ✅ |
| 7 | اللهجات والـ Router والمتحدثون | ✅ |
| 8 | محرر المراجعة وحلقة التغذية الراجعة | ✅ |
| 9 | Fine-tuning (LoRA) | ✅ |
| 10 | API وDocker والتغليف التجاري | ✅ |

## ملاحظات قانونية

تحميل الصوت من يوتيوب قد يخالف شروط المنصة، خصوصاً تجارياً. للنسخة المدفوعة يُفضَّل رفع المستخدم لملفه بنفسه. راجع تراخيص النماذج والبيانات قبل أي استخدام تجاري. لم يُضَف ملف LICENSE بعد: اخترْه بحسب نموذج عملك (MIT/Apache مفتوح، أو مغلق للنسخة التجارية).
# arabic-yt-transcriber
