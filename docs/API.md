# مرجع واجهة HTTP

كل الطلبات (عدا `/healthz` و`/readyz`) تتطلب `Authorization: Bearer <مفتاح>`. الأخطاء كلها بصيغة:

```json
{"error": {"code": "quota_exceeded", "message": "..."}}
```

## رفع مهمة

```bash
curl -H "Authorization: Bearer $KEY" https://api.example.com/v1/jobs \
  -F file=@lecture.mp3 -F formats=srt,docx -F language=ar -F mode=verbatim \
  -F glossary="الشاطبي،الموافقات" -F training_consent=false
```

| الحقل | القيم | ملاحظات |
|---|---|---|
| `file` | صوت/فيديو | امتداد من القائمة المسموحة؛ الحجم ≤ `max_upload_mb`؛ المدة تُفحص بـ ffprobe |
| `formats` | `srt,vtt,txt,json,docx` | افتراضي `srt,txt,json` |
| `mode` | `verbatim` \| `clean` | سياسة الكتابة (طبق الأصل أو حذف الحشو) |
| `language` | `ar`... | الافتراضي: اكتشاف تلقائي |
| `glossary` | أسماء/مصطلحات | مفصولة بفواصل أو أسطر؛ تحسّن الأعلام والمصطلحات النادرة |
| `training_consent` | `true`/`false` | **false افتراضياً**؛ true يسمح بحفظ الصوت لتحسين النموذج |
| `diarize` | `true`/`false` | يعمل فقط إن فعّله الخادم |

الرد `202`: `{"id", "status": "queued", "queue_position", ...}`.

## المتابعة والنتائج

| الطريق | الوصف |
|---|---|
| `GET /v1/jobs/{id}` | الحالة: `queued` → `running` → `done` \| `failed` (أو `cancelled`) ؛ عند `done` حقل `results` فيه روابط التنزيل |
| `GET /v1/jobs/{id}/result/{fmt}` | تنزيل ملف النتيجة |
| `GET /v1/jobs?limit=50&offset=0` | مهامك الأحدث أولاً |
| `DELETE /v1/jobs/{id}` | يلغي المنتظرة، ويحذف نتائج المنتهية فوراً. الجارية: `409` |
| `GET /v1/usage?month=YYYY-MM` | المستهلك والمحجوز والمتبقي من حصتك |

**لا يوجد webhook بعد:** استعلم عن الحالة بفاصل معقول (مثلاً كل 5–10 ثوانٍ). المهام الطويلة تأخذ دقائق.

## رموز الأخطاء

| HTTP | الرمز | المعنى |
|---|---|---|
| 400 | `url_not_supported` | تحميل الروابط غير مدعوم: ارفع الملف |
| 400 | `unreadable_media` / `empty_file` | الملف تالف أو فارغ |
| 401 | `unauthorized` / `invalid_key` | مفتاح ناقص أو غير صالح/ملغى |
| 403 | `monthly_quota` | تجاوز الحصة الشهرية (تشمل المهام الجارية المحجوزة) |
| 403 | `forbidden` | مسار للمسؤولين |
| 404 | `not_found` | مهمة غير موجودة **أو ليست لك** (لا نفرّق عمداً) |
| 409 | `not_ready` / `job_running` | النتيجة لم تجهز / لا يمكن إيقاف مهمة جارية |
| 410 | `expired` | حُذفت النتائج بحسب سياسة الاحتفاظ |
| 413 | `file_too_large` / `file_too_long` | تجاوز حجم/مدة الملف المسموحة |
| 415 | `unsupported_type` | امتداد غير مسموح |
| 422 | `invalid_request` | خيار غير صالح (صيغة، mode، language...) |
| 429 | `too_many_jobs` | تجاوز عدد المهام المتزامنة |
| 429 | `rate_limited` | طلبات كثيرة؛ انتظر `Retry-After` ثوانٍ |

## المسؤول (`role=admin`)

`POST /v1/admin/users` · `POST /v1/admin/users/{id}/keys` · `DELETE /v1/admin/keys/{key_id}` ·
`POST /v1/admin/users/{id}/deactivate` · `GET /v1/admin/usage?month=&format=csv` · `GET /v1/admin/stats`.
في `POST /v1/admin/users`: حقل غير مذكور = الافتراضي، و`null` صريح = بلا حد.

## الفوترة والدقة

- تُحتسب الدقائق **بمدة الصوت الفعلية** عند النجاح فقط؛ الفاشلة لا تُفوتَر، وإعادة المحاولة لا تفوتر مرتين.
- لا تضمن الخدمة دقة 100%: انظر وثيقة الدقة الموثَّقة (`docs/LEGAL.md` §6).
