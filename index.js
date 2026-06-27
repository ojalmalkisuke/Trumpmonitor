const https = require("https");
const http = require("http");
const DISCORD_WEBHOOK_URL = process.env.DISCORD_WEBHOOK_URL;
const POLL_INTERVAL_MS = 60 * 1000; // 1分

if (!DISCORD_WEBHOOK_URL) {
  console.error("ERROR: DISCORD_WEBHOOK_URL が設定されていません");
  process.exit(1);
}

// Google News RSS（トランプ関連キーワード）
const RSS_URLS = [
  "https://news.google.com/rss/search?q=Trump+statement&hl=en-US&gl=US&ceid=US:en",
  "https://news.google.com/rss/search?q=Trump+says&hl=en-US&gl=US&ceid=US:en",
];

const seenIds = new Set();
let isFirstRun = true;

function fetchUrl(url) {
  return new Promise((resolve, reject) => {
    const client = url.startsWith("https") ? https : http;
    const req = client.get(url, { headers: { "User-Agent": "Mozilla/5.0" } }, (res) => {
      if (res.statusCode === 301 || res.statusCode === 302) {
        return fetchUrl(res.headers.location).then(resolve).catch(reject);
      }
      let data = "";
      res.on("data", (chunk) => (data += chunk));
      res.on("end", () => resolve(data));
    });
    req.on("error", reject);
  });
}

function parseRSS(xml) {
  const items = [];
  const itemRegex = /<item>([\s\S]*?)<\/item>/g;
  let match;
  while ((match = itemRegex.exec(xml)) !== null) {
    const block = match[1];
    const get = (tag) => {
      const m = block.match(
        new RegExp(
          `<${tag}[^>]*><!\\[CDATA\\[([\\s\\S]*?)\\]\\]><\\/${tag}>|<${tag}[^>]*>([\\s\\S]*?)<\\/${tag}>`
        )
      );
      return m ? (m[1] || m[2] || "").trim() : "";
    };
    const title = get("title");
    const link = get("link") || block.match(/<link[^>]*>([^<]+)/)?.[1] || "";
    const pubDate = get("pubDate");
    const id = get("guid") || link;
    if (title && id) {
      items.push({ id, title, link, pubDate });
    }
  }
  return items;
}

function isTrumpRelated(title) {
  const keywords = ["trump", "donald", "mar-a-lago", "truth social"];
  const t = title.toLowerCase();
  return keywords.some((k) => t.includes(k));
}

async function sendDiscord(item) {
  const payload = JSON.stringify({
    username: "Trump Monitor",
    avatar_url:
      "https://upload.wikimedia.org/wikipedia/commons/thumb/5/56/White_shark.jpg/20px-White_shark.jpg",
    embeds: [
      {
        color: 0xff0000,
        title: item.title,
        url: item.link,
        footer: { text: item.pubDate },
      },
    ],
  });

  return new Promise((resolve, reject) => {
    const url = new URL(DISCORD_WEBHOOK_URL);
    const req = https.request(
      {
        hostname: url.hostname,
        path: url.pathname + url.search,
        method: "POST",
        headers: {
          "Content-Type": "application/json",
          "Content-Length": Buffer.byteLength(payload),
        },
      },
      (res) => {
        res.resume();
        if (res.statusCode >= 200 && res.statusCode < 300) resolve();
        else reject(new Error(`Discord returned ${res.statusCode}`));
      }
    );
    req.on("error", reject);
    req.write(payload);
    req.end();
  });
}

async function poll() {
  console.log(`[${new Date().toISOString()}] スキャン中...`);
  const allItems = [];
  for (const url of RSS_URLS) {
    try {
      const xml = await fetchUrl(url);
      const items = parseRSS(xml);
      allItems.push(...items);
    } catch (e) {
      console.error(`RSSフェッチエラー: ${e.message}`);
    }
  }

  // 重複除去
  const unique = Array.from(new Map(allItems.map((i) => [i.id, i])).values());
  const fresh = unique.filter((i) => isTrumpRelated(i.title) && !seenIds.has(i.id));

  if (isFirstRun) {
    // 初回は既読として登録するだけ（通知しない）
    unique.forEach((i) => seenIds.add(i.id));
    console.log(`初回スキャン完了: ${unique.length}件を既読登録`);
    isFirstRun = false;
    return;
  }

  console.log(`新着: ${fresh.length}件`);
  for (const item of fresh) {
    seenIds.add(item.id);
    try {
      await sendDiscord(item);
      console.log(`通知送信: ${item.title}`);
      await new Promise((r) => setTimeout(r, 500)); // rate limit対策
    } catch (e) {
      console.error(`Discord送信エラー: ${e.message}`);
    }
  }
}

// ヘルスチェック用の簡易HTTPサーバー（Render必須）
const server = http.createServer((req, res) => {
  res.writeHead(200);
  res.end("Trump Monitor is running");
});
server.listen(process.env.PORT || 3000, () => {
  console.log("ヘルスチェックサーバー起動");
});

// 初回即時実行 → 以後1分ごと
poll();
setInterval(poll, POLL_INTERVAL_MS);
console.log("Trump Monitor 起動完了");
