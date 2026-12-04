"""Report measured metrics from an existing interactive training notebook.

Download a private report-only connection from IFA Studio; never use an account JWT.
Keep the connection in runtime memory and do not print it or commit it to GitHub.
"""
import json, math, re
from datetime import datetime, timezone
from urllib.parse import urlsplit
from urllib.request import Request, build_opener, HTTPRedirectHandler
from urllib.error import HTTPError, URLError

METRICS = {"loss", "eval_loss", "train_loss", "epoch", "accuracy", "cer", "wer",
           "perplexity", "global_step", "max_steps", "parameters", "checkpoint_step", "learning_rate"}

class NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None

class StudioReporter:
    def __init__(self, connection):
        if isinstance(connection, (bytes, str)):
            connection = json.loads(connection)
        self.run_id = connection["runId"]
        self._token = connection["token"]
        self._url = connection["reportUrl"]
        if not re.fullmatch(r"[a-f0-9-]{36}", self.run_id):
            raise ValueError("Invalid run ID")
        if not re.fullmatch(r"[a-f0-9]{64}", self._token):
            raise ValueError("Invalid reporting credential")
        if self._url != "https://bwenge.space/api/ifa-report/" + self.run_id:
            raise ValueError("Unexpected report endpoint")
        if connection.get("scope") != "report-only":
            raise ValueError("Expected a scoped reporting credential")
        expiry = datetime.fromisoformat(connection["expiresAt"].replace("Z","+00:00"))
        if expiry <= datetime.now(timezone.utc):
            raise ValueError("Reporting credential expired")
        self._opener = build_opener(NoRedirect())

    def report(self, status="running", message="", **metrics):
        if status not in {"preparing","running","succeeded","failed"}:
            raise ValueError("Invalid training status")
        clean = {k: float(v) for k,v in metrics.items() if k in METRICS and
                 isinstance(v,(int,float)) and not isinstance(v,bool) and math.isfinite(v) and v >= 0}
        body = {"status":status,"message":str(message)[:500],"metrics":clean}
        try:
            import torch
            if torch.cuda.is_available():
                free,total=torch.cuda.mem_get_info()
                body["gpu"]={"name":torch.cuda.get_device_name(0),"memoryUsed":(total-free)/2**30,"memoryTotal":total/2**30}
        except Exception:
            pass
        request = Request(self._url, data=json.dumps(body).encode(), method="POST",
                          headers={"Content-Type":"application/json","Authorization":"Bearer "+self._token})
        try:
            with self._opener.open(request,timeout=8) as response:
                return response.status == 204
        except HTTPError as exc:
            print("IFA reporting rejected:",exc.code)
        except (URLError,TimeoutError,OSError):
            print("IFA reporting unavailable; training may continue locally.")
        return False

    def __repr__(self):
        return "StudioReporter(run_id="+self.run_id+", token=<redacted>)"
