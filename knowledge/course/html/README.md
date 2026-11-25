# 离线 HTML 讲义

用浏览器直接打开本目录中的 `index.html`（无需启动网络服务，也不加载外网公式或字体 CDN）。

生成（在课程根目录）：

```bash
python3 tools/build_html.py
```

Windows：`py -3 tools\build_html.py`

公式由 `tools/latex_mathml.py` 把 `\[...\]`、`$$...$$`、`$...$`、`\(...\)` 转为本地 MathML（代码块内不转换）。31 章均为正式页面。
