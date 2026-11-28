# Copyright 2026 QiangQiang He <qqh@smail.nju.edu.cn>
# SPDX-License-Identifier: Apache-2.0
"""Optional Controller-owned experiment logging without host or path uploads."""

import json
import os

from utils.checkpoint import write_json


class SwanLabLogger:
    def __init__(self, config, run_dir):
        self.config, self.run_dir, self.run = config, run_dir, None

    def start(self):
        options = self.config["run"]["swanlab"]
        if not options["enabled"]:
            return
        import swanlab

        online = options["mode"] == "online"
        if online and not os.environ.get("SWANLAB_API_KEY"):
            raise ValueError("Online SwanLab logging requires SWANLAB_API_KEY in the environment.")
        identity = self.run_dir / "swanlab_id.json"
        resume = json.loads(identity.read_text()) if online and identity.exists() else {}
        policy = self.config["run"]["policy"]
        public_config = {
            "algorithm": self.config["algorithm"],
            "seed": self.config["run"]["seed"],
            "lora": policy["lora"],
            "batch_size": self.config["controller"]["train_prompt_batch_size"],
        }
        settings = swanlab.Settings(
            interactive=False,
            terminal={"proxy_type": "none"},
            probe={"hardware": False, "runtime": False, "repository": False},
        )
        self.run = swanlab.init(
            project=options["project"],
            workspace=options.get("workspace"),
            experiment_name=self.config["run"]["name"],
            config=public_config,
            mode=options["mode"],
            logdir=str(self.run_dir / "swanlab"),
            settings=settings,
            **({"id": resume["id"], "resume": "must"} if resume else {}),
        )
        if online:
            write_json(identity, {"id": self.run.id})

    def log(self, values, step, namespace):
        if self.run:
            self.run.log({f"{namespace}/{key}": value for key, value in values.items()}, step=step)

    def finish(self, failed=False):
        if self.run:
            self.run.finish(state="crashed" if failed else "success")
