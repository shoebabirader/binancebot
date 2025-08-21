import smtplib
from email.mime.text import MIMEText
from email.mime.multipart import MIMEMultipart
from urllib import request, parse
import json
import logging

class Notifier:
    def __init__(self, config: dict | None):
        self.enabled = False
        self.email_cfg = None
        self.tg_cfg = None
        if not config:
            return
        self.enabled = bool(config.get('enabled', False))
        self.email_cfg = config.get('email') or {}
        self.tg_cfg = config.get('telegram') or {}

    def notify(self, subject: str, message: str):
        if not self.enabled:
            return
        try:
            self._notify_email(subject, message)
        except Exception as e:
            logging.warning(f"Email notify failed: {e}")
        try:
            self._notify_telegram(f"{subject}\n{message}")
        except Exception as e:
            logging.warning(f"Telegram notify failed: {e}")

    def _notify_email(self, subject: str, body: str):
        cfg = self.email_cfg or {}
        if not cfg.get('enabled'):
            return
        smtp_host = cfg.get('smtp_host')
        smtp_port = int(cfg.get('smtp_port', 587))
        username = cfg.get('username')
        password = cfg.get('password')
        to_addr = cfg.get('to')
        from_addr = cfg.get('from') or username
        if not (smtp_host and username and password and to_addr):
            return
        msg = MIMEMultipart()
        msg['From'] = from_addr
        msg['To'] = to_addr
        msg['Subject'] = subject
        msg.attach(MIMEText(body, 'plain'))
        with smtplib.SMTP(smtp_host, smtp_port) as server:
            server.starttls()
            server.login(username, password)
            server.sendmail(from_addr, [to_addr], msg.as_string())

    def _notify_telegram(self, text: str):
        cfg = self.tg_cfg or {}
        if not cfg.get('enabled'):
            return
        bot_token = cfg.get('bot_token')
        chat_id = cfg.get('chat_id')
        if not (bot_token and chat_id):
            return
        url = f"https://api.telegram.org/bot{bot_token}/sendMessage"
        data = parse.urlencode({'chat_id': chat_id, 'text': text}).encode()
        req = request.Request(url, data=data)
        with request.urlopen(req, timeout=10) as resp:
            _ = resp.read()


