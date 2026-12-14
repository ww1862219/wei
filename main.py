#!/usr/bin/env python3
"""Wei 的第一个程序：今日宜忌"""
import random
from datetime import date

GOOD = ["写代码", "投简历", "健身", "早睡", "学习新技能", "整理房间"]
BAD = ["熬夜", "拖延", "冲动消费", "久坐不动"]
WORDS = ["慢慢来，比较快。", "先完成，再完美。", "保持好奇心。"]

def main():
    random.seed(date.today().toordinal())
    print(f"今日 {date.today()}")
    print("宜：" + "、".join(random.sample(GOOD, 2)))
    print("忌：" + "、".join(random.sample(BAD, 2)))
    print(random.choice(WORDS))

if __name__ == "__main__":
    main()
