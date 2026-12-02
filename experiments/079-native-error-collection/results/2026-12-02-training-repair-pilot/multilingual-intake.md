# 八份复核后的训练纠错对

从 065 的真实错答出发，保留相同题面和回答格式，修正后的答案逐题通过原生测试和额外用例。八份样本来自互不相同的训练题，包含 5 份 Python、1 份 JavaScript 和 2 份 C++。每对的回答长度相差至多 10%，均在 512 token 内完整结束。共通过 60 项原生检查和 2391 个额外用例。大量输入来自同一问题，整题数量按 8 计。这些示范尚未用于更新模型。

079 里所有在预算内完整结束、两次都在 C++ 执行阶段失败的答卷共两份。编译器确认它们都使用了 C++17 不提供的 `std::popcount`。保留原实现结构，使用 C++17 的 `std::bitset<64>::count()` 后，分别通过 8 和 7 条上游断言，另通过 371 和 256 个对照输入。两道题属于同一种编译兼容错误。JavaScript 的一份修正针对局部变量声明，两次执行均覆盖棋盘大小的整个约定范围。

[八对样本的匿名计数](multilingual-intake.csv) · [验收统计和私有材料哈希](multilingual-intake.json) · [JavaScript 的独立验证](../../../082-multilingual-native-errors/results/2026-12-02-multilingual-errors/integer-cases.md)
