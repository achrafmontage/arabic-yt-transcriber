"""يولّد eval/datasets/sample: مجموعة *تركيبية* صغيرة لاختبار منظومة التقييم وCI.

ليست للقياس الحقيقي: المخرجات «الخام» مكتوبة يدوياً بأخطاء تشبه أخطاء ASR.
المجموعة الذهبية الحقيقية تُبنى من فيديوهاتك (انظر eval/README.md).
"""

from __future__ import annotations

import json
from pathlib import Path

from transcriber.types import Segment, Transcript, Word

ROOT = Path(__file__).parent / "datasets" / "sample"
LOW, HIGH = 0.9, 0.3  # أخطاء ASR تحمل ثقة منخفضة عادةً

# (id, dialect, quality, title, مرجع, [(كلمة خاطئة في المخرج بدل كلمة المرجع, ثقتها)])
ITEMS = [
    ("msa_001", "msa", "clean", "شرح الأربعين النووية الحديث الأول",
     "عن أمير المؤمنين أبي حفص عمر بن الخطاب رضي الله عنه قال سمعت رسول الله صلى الله عليه وسلم "
     "يقول إنما الأعمال بالنيات وإنما لكل امرئ ما نوى هذا الحديث من الأربعين النووية",
     {"بن": ("ابن", 0.4), "امرئ": ("امرء", 0.35), "النووية": ("النووبه", 0.3)}),
    ("msa_002", "msa", "clean", "تفسير سورة الفاتحة",
     "الحمد لله رب العالمين الرحمن الرحيم مالك يوم الدين إياك نعبد وإياك نستعين",
     {"مالك": ("ملك", 0.4)}),
    ("ma_001", "ma", "clean", "حوار بالدارجة المغربية",
     "واش بغيتي نمشيو للسوق دابا ولا نتسناو شوية باش نديرو القهوة",
     {"نتسناو": ("نتسنا", 0.3)}),
    ("ma_002", "ma", "noisy", "حوار بالدارجة المغربية",
     "الله يخليك عاود ليا شنو قلتي ما سمعتكش مزيان",
     {"شنو": ("شنوا", 0.45), "سمعتكش": ("سمعتك", 0.3)}),
    ("eg_001", "eg", "clean", "حوار بالمصرية",
     "احنا رايحين السوق دلوقتي عشان نشتري شوية خضار وبعدين نرجع البيت",
     {"دلوقتي": ("دلوقت", 0.4)}),
    ("eg_002", "eg", "phone", "حوار بالمصرية",
     "هو ده اللي كنت بقولك عليه امبارح فاكر",
     {"ده": ("دا", 0.5), "فاكر": ("فاكره", 0.3)}),
]  # fmt: skip


def build() -> None:
    (ROOT / "references").mkdir(parents=True, exist_ok=True)
    (ROOT / "raw" / "baseline").mkdir(parents=True, exist_ok=True)
    manifest = {
        "name": "sample (synthetic)",
        "policy": "verbatim",
        "items": [],
    }
    for item_id, dialect, quality, title, ref, errors in ITEMS:
        (ROOT / "references" / f"{item_id}.txt").write_text(ref + "\n", encoding="utf-8")
        words, t = [], 0.0
        for w in ref.split():
            text, conf = errors.get(w, (w, LOW))
            words.append(Word(start=t, end=t + 0.4, text=text, confidence=conf))
            t += 0.4
        seg = Segment(
            start=0.0,
            end=t,
            text=" ".join(w.text for w in words),
            words=words,
            confidence=sum(w.confidence or 0 for w in words) / len(words),
        )
        raw = Transcript(
            segments=[seg],
            language="ar",
            metadata={"title": title, "video": {"title": title, "chapters": [], "tags": []}},
        )
        (ROOT / "raw" / "baseline" / f"{item_id}.json").write_text(raw.to_json(), encoding="utf-8")
        manifest["items"].append(
            {
                "id": item_id,
                "reference": f"references/{item_id}.txt",
                "dialect": dialect,
                "quality": quality,
                "title": title,
                "notes": "synthetic",
            }
        )
    (ROOT / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )


if __name__ == "__main__":
    build()
    print(f"wrote {ROOT}")
