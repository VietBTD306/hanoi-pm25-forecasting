"""CLI khởi chạy Crawler Automation: chế độ chạy 1 lần (--run-once) hoặc chạy nền theo Cron (--daemon)."""

from __future__ import annotations

import argparse
import logging

from pm25_hanoi.ingestion.scheduler import HanoiCrawlerPipeline, HanoiCrawlerScheduler

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-7s | %(name)s | %(message)s",
)


def main() -> None:
    parser = argparse.ArgumentParser(description="Chạy bộ Crawler tự động thu thập PM2.5 & Khí tượng Hà Nội.")
    parser.add_argument(
        "--mode",
        choices=["once", "daemon"],
        default="once",
        help="once: chạy ngay 1 lần để kiểm thử/backfill; daemon: chạy liên tục theo lịch Cron trong configs/crawler.yaml.",
    )
    parser.add_argument(
        "--job",
        choices=["hourly", "daily", "all"],
        default="all",
        help="Chọn job cần chạy khi --mode once.",
    )
    args = parser.parse_args()

    if args.mode == "daemon":
        HanoiCrawlerScheduler().start()
    else:
        pipeline = HanoiCrawlerPipeline()
        if args.job in ("hourly", "all"):
            pipeline.run_hourly_short_term_job()
        if args.job in ("daily", "all"):
            pipeline.run_daily_long_term_job()


if __name__ == "__main__":
    main()
