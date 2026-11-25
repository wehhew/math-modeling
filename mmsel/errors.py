"""面向用户的错误。不要把堆栈、绝对路径或密钥写进 message。"""


class UserFacingError(Exception):
    """可直接展示给用户的中文说明。"""

    def __init__(self, message: str):
        super().__init__(message)
        self.message = message


def public_fail_text(exc: BaseException) -> str:
    """把第三方异常收成不含路径和堆栈的短句。"""
    if isinstance(exc, UserFacingError):
        return exc.message
    text = str(exc) or exc.__class__.__name__
    lowered = text.lower()
    if "decode" in lowered or "codec" in lowered or "utf-8" in lowered or "unicode" in lowered:
        return "无法用所选编码解码这个文件。请显式改用 utf-8、utf-8-sig 或 gb18030，不要指望工具猜编码。"
    if "traceback" in lowered or "/" in text or "\\" in text or "\n" in text:
        return "处理失败。工具已隐藏内部细节，请检查表格、字段角色和任务是否符合说明。"
    text = " ".join(text.split())
    if len(text) > 160:
        text = text[:160] + "…"
    return "处理失败：" + text
