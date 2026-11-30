# 第三方源码与许可证

| 内容 | 来源 | 固定版本 | 本项目的处理 |
| --- | --- | --- | --- |
| `sapiens/` | https://github.com/facebookresearch/sapiens2 | `7e5bae88456ac418ff0e58e74106c9fe192055d4` | 保留官方源码与文件头，无改写；运行时由 `sapiens2_pose/` 调用 |
| `LICENSE` | 同上 `LICENSE.md` | 同上 | 原文保留 |

官方每个源码文件都按 Git blob SHA 对照上述固定 commit 核验，清单为 `UPSTREAM_SOURCE.json`。本仓库不携带模型权重、示例人物照片、GPU 编译器、私有动态库或实验数据。

`sapiens2_pose/` 和中文 Cookbook 是本项目的推理集成层，随本项目按根目录 Sapiens2 License 分发；第三方运行依赖继续遵循各自许可证。没有将 Meta 原代码改标为 MIT/Apache。
