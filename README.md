# 技术可行性证据包

本包将云端原始记录与本地派生分析明确分开。整理日期：2026-12-03。原V1、诊断及V2均保留，V2验收失败、未采纳部署。

## 阅读顺序

1. results/retrieval_article_dedup_40q.json：历史检索摘要。结合data/evaluation/retrieval_article_dedup_40q.jsonl核对逐题排名。
2. analysis/feasibility_retrieval_review/label_audit_40.csv及goldset_40_ai_review_proposal.jsonl：AI辅助标签修订提案，不是已获专家确认的金标准。retrieval_comparison.csv分别保留两套标签口径。
3. results/feasibility_e2e_12_v1/：12题V1原始请求、响应、日志和运行凭证。
4. results/feasibility_diagnostic_12_attempt2/：GPU恢复后的有效诊断重放。包含Top-20、Top-5、上下文和校验前草稿，不是倒填的历史V1草稿。
5. results/feasibility_regression_12_v2/：12题V2首次回归。10题调用LLM，2题为确定性缺数据及联系提示。
6. analysis/feasibility_fault_regression/：最终逐题比较、验收表、报告与代码差异；早期准备清单/失败启动记录只作历史附件。
7. project/、runtime_models/：读取的原API、检索、嵌入及实验副本代码与模型配置。三个批次的runtime_receipt.json记录历史软件版本与GPU配置。
8. external_sources/：网络官方资料与企业资料清单；外部宣传和模型规格不能替代本项目实测。

## 指标解释

V1：5次ok、7次引用拦截；AI辅助审核PASS/PARTIAL/FAIL为2/3/7。诊断重放复现5/7。V2：2次ok、2次human_handoff_required、8次拦截；严格审核3/1/8，原通过的WITHDRAWAL_EN退化。核心依据进入上下文9/10→10/10，不是独立准确率，也不是Recall@5。
40题比较必须使用同一套标签；不要把历史80条混合语言统计与40题同语种摘要直接比较。模型Token是自托管资源观察，不是外购API账单。

## 来源、完整性与版本

provenance.json区分fresh_remote_read与local_derived_analysis，记录私有原件SHA256、发布副本SHA256及脱敏标志。原路径占位替换后的文件不再与原SHA256相同；校验发布包请用MANIFEST.json。旧实验manifest是历史证据，不能用来验证脱敏副本。
模型配置已保存，但当时未记录精确上游提交号或全量权重SHA256，因此不能保证跨时间逐位复现。未包含模型权重、完整索引二进制或第三方网页图片；这是审计证据包，不是开箱即运行的完整部署仓库。

## GitHub使用建议

上传本目录，而不是整个本机项目目录；勿上传github_evidence_private、remote_ops.py、SSH连接脚本或凭据。建议提交后使用commit链接或release标签在报告引用。仓库文件有哈希不等于经过独立专家审核。所有评价按AI辅助审核说明。
本仓库用于公开研究证据，不能作为已部署的在线客服服务。实验与本人代码的许可证由仓库所有者决定；第三方法规、网页和组件各按其原始来源及许可处理，不为整个材料包默认套用开源许可证。

## 本地核对

运行 `python verify_evidence.py` 检查公开副本哈希与三批用例数量。报告入口：[`文件索引与上传说明.html`](文件索引与上传说明.html)。
