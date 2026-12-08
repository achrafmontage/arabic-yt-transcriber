class TranscriberError(Exception):
    """أساس كل أخطاء المشروع."""


class IngestError(TranscriberError):
    """فشل تحميل المصدر أو قراءته."""


class AudioError(TranscriberError):
    """فشل معالجة الصوت (ffmpeg، صيغة غير مدعومة...)."""


class MissingDependencyError(TranscriberError):
    """مكتبة/أداة اختيارية غير مثبتة؛ الرسالة تقول كيف تُثبَّت."""


class LLMError(TranscriberError):
    """فشل استدعاء نموذج التصحيح اللغوي."""


class UnknownBackendError(TranscriberError, KeyError):
    """اسم محرك ASR غير مسجَّل."""

    def __str__(self) -> str:
        return str(self.args[0]) if self.args else ""
