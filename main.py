import os
import json
import base64
import uuid
import textwrap
from io import BytesIO
import requests
import numpy as np
from bs4 import BeautifulSoup
from PIL import Image, ImageDraw, ImageFont
import edge_tts
from moviepy.editor import (
    ImageClip,
    AudioFileClip,
    CompositeAudioClip,
    concatenate_videoclips,
    vfx,
    afx
)
from moviepy.audio.AudioClip import AudioArrayClip
from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse
from pydantic import BaseModel
from google import genai

app = FastAPI()
client = genai.Client(api_key=os.environ.get("GEMINI_API_KEY"))
PEXELS_API_KEY = os.environ.get("PEXELS_API_KEY")

WIDTH, HEIGHT = 720, 1280
FONT_PATH = "NotoSansTelugu-Regular.ttf"
BGM_PATH = "bgm.mp3"

def ensure_font():
    if not os.path.exists(FONT_PATH):
        url = "https://github.com"
        r = requests.get(url)
        with open(FONT_PATH, "wb") as f:
            f.write(r.content)

ensure_font()

def get_pexels_background(query: str, fallback_color: tuple) -> Image.Image:
    """Pexels నుండి నిలువు (Portrait) ఫోటో తెచ్చి, టెక్స్ట్ కనిపించేలా డార్క్ ఓవర్‌లే వేస్తుంది"""
    if PEXELS_API_KEY and query:
        try:
            headers = {"Authorization": PEXELS_API_KEY}
            params = {"query": query, "orientation": "portrait", "per_page": 1}
            res = requests.get("https://pexels.com", headers=headers, params=params, timeout=10)
            data = res.json()
            if data.get("photos"):
                img_url = data["photos"][0]["src"]["large"]
                img_res = requests.get(img_url, timeout=10)
                bg_img = Image.open(BytesIO(img_res.content)).convert("RGBA")
                bg_img = bg_img.resize((WIDTH, HEIGHT), Image.Resampling.LANCZOS)
                
                # అక్షరాలు స్పష్టంగా కనిపించడానికి 72% Dark Overlay వేయడం
                overlay = Image.new("RGBA", (WIDTH, HEIGHT), (10, 15, 30, 185))
                combined = Image.alpha_composite(bg_img, overlay)
                return combined.convert("RGB")
        except Exception as e:
            print(f"Pexels fetch failed for '{query}': {e}")
            
    # ఫోటో రాకపోతే సాధారణ రంగు బ్యాక్‌గ్రౌండ్ ఇవ్వడం
    return Image.new("RGB", (WIDTH, HEIGHT), color=fallback_color)

def get_bgm_clip(duration: float):
    if os.path.exists(BGM_PATH):
        bgm = AudioFileClip(BGM_PATH)
        bgm = afx.audio_loop(bgm, duration=duration)
    else:
        fps = 44100
        t = np.linspace(0, duration, int(fps * duration), endpoint=False)
        wave = (
            0.4 * np.sin(2 * np.pi * 261.63 * t) +
            0.3 * np.sin(2 * np.pi * 329.63 * t) +
            0.3 * np.sin(2 * np.pi * 392.00 * t)
        )
        pulse = 0.7 + 0.3 * np.sin(2 * np.pi * 0.25 * t)
        stereo_wave = np.column_stack((wave * pulse, wave * pulse))
        bgm = AudioArrayClip(stereo_wave, fps=fps)

    return bgm.volumex(0.10).fx(afx.audio_fadeout, 1.5)

class PassageRequest(BaseModel):
    input_data: str

def extract_text_from_url(url: str) -> str:
    headers = {"User-Agent": "Mozilla/5.0"}
    try:
        res = requests.get(url, headers=headers, timeout=15)
        res.raise_for_status()
        soup = BeautifulSoup(res.text, "html.parser")
        paragraphs = soup.find_all("p")
        article_text = "\n".join([p.get_text().strip() for p in paragraphs if len(p.get_text().strip()) > 40])
        if len(article_text) < 150:
            raise ValueError("పేజీ నుండి సమాచారం రాలేదు (Paid ఆర్టికల్ కావచ్చు). నేరుగా టెక్స్ట్ పేస్ట్ చేయండి.")
        return article_text
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"URL లోపం: {str(e)}")

def create_slide_image(title: str, main_text: str, sub_text: str, search_query: str, fallback_color: tuple, filename: str):
    # Pexels ఫోటో లేదా ఫాల్‌బ్యాక్ కలర్ తీసుకోవడం
    img = get_pexels_background(search_query, fallback_color)
    draw = ImageDraw.Draw(img)
    
    # బార్డర్
    draw.rectangle([30, 60, WIDTH - 30, HEIGHT - 60], outline=(255, 255, 255), width=3)

    title_font = ImageFont.truetype(FONT_PATH, 42)
    main_font = ImageFont.truetype(FONT_PATH, 38)
    sub_font = ImageFont.truetype(FONT_PATH, 34)

    draw.text((60, 110), title, font=title_font, fill=(255, 215, 0))
    wrapped_main = textwrap.fill(main_text, width=26)
    draw.multiline_text((60, 260), wrapped_main, font=main_font, fill=(255, 255, 255), spacing=18)

    if sub_text:
        draw.line([(60, 720), (WIDTH - 60, 720)], fill=(200, 200, 200), width=2)
        wrapped_sub = textwrap.fill(sub_text, width=28)
        draw.multiline_text((60, 760), wrapped_sub, font=sub_font, fill=(144, 238, 144), spacing=16)

    img.save(filename)

@app.get("/", response_class=HTMLResponse)
async def get_home():
    with open("index.html", "r", encoding="utf-8") as f:
        return f.read()

@app.post("/generate-video")
async def generate_shorts_video(req: PassageRequest):
    user_input = req.input_data.strip()
    passage_text = extract_text_from_url(user_input) if user_input.startswith(("http://", "https://")) else user_input

    prompt = f"""
    Analyze this editorial passage and return ONLY a valid JSON object (no markdown, no backticks) with this exact structure:
    {{
      "summary_topic": "2-word English visual search keyword for the article topic (e.g. 'indian economy' or 'parliament building')",
      "summary": "A clear 3-line summary in simple English.",
      "words": [
        {{
          "word": "English Word",
          "visual_keyword": "2-word simple concrete visual keyword for Pexels photo search (e.g. for 'Gallop' use 'running horse')",
          "meaning": "తెలుగు అర్థం",
          "example": "తెలుగు ఉదాహరణ వాక్యం"
        }}
      ]
    }}
    Pick exactly 3 difficult words from the passage so the video fits within YouTube Shorts (under 60 seconds).

    Passage:
    {passage_text}
    """

    response = client.models.generate_content(
        model="gemini-2.5-flash",
        contents=prompt
    )
    
    raw_json = response.text.strip().removeprefix("```json").removesuffix("```").strip()
    try:
        content_data = json.loads(raw_json)
    except Exception:
        raise HTTPException(status_code=500, detail="AI నుండి సరైన ఫార్మాట్ రాలేదు. మళ్లీ ప్రయత్నించండి.")

    session_id = str(uuid.uuid4())
    temp_files = []
    video_clips = []
    voice = "te-IN-MohanNeural"

    try:
        # --- స్లైడ్ 1: SUMMARY (ఆర్టికల్ టాపిక్ ఫోటోతో) ---
        sum_audio_path = f"/tmp/{session_id}_sum.mp3"
        sum_img_path = f"/tmp/{session_id}_sum.png"
        temp_files.extend([sum_audio_path, sum_img_path])

        comm = edge_tts.Communicate(f"Editorial Summary. {content_data['summary']}", voice)
        await comm.save(sum_audio_path)

        create_slide_image(
            title="📰 THE HINDU SUMMARY",
            main_text=content_data["summary"],
            sub_text="కఠిన పదాల అర్థాలు తర్వాత వస్తాయి...",
            search_query=content_data.get("summary_topic", "newspaper"),
            fallback_color=(20, 33, 61),
            filename=sum_img_path
        )

        audio_clip = AudioFileClip(sum_audio_path)
        img_clip = (ImageClip(sum_img_path)
                    .set_duration(audio_clip.duration + 0.5)
                    .set_audio(audio_clip)
                    .fx(vfx.fadein, 0.5)
                    .fx(vfx.fadeout, 0.5))
        video_clips.append(img_clip)

        # --- స్లైడ్ 2, 3, 4: VOCABULARY (ప్రతి పదానికి తగ్గ ఫోటోతో) ---
        colors = [(27, 67, 50), (60, 9, 108), (89, 13, 34)]
        for idx, item in enumerate(content_data.get("words", [])[:3]):
            w_audio_path = f"/tmp/{session_id}_w{idx}.mp3"
            w_img_path = f"/tmp/{session_id}_w{idx}.png"
            temp_files.extend([w_audio_path, w_img_path])

            spoken_text = f"{item['word']}. తెలుగు అర్థం: {item['meaning']}. ఉదాహరణ: {item['example']}"
            comm = edge_tts.Communicate(spoken_text, voice)
            await comm.save(w_audio_path)

            create_slide_image(
                title=f"💡 WORD #{idx + 1}",
                main_text=f"{item['word']}\n\nఅర్థం: {item['meaning']}",
                sub_text=f"ఉదాహరణ:\n\"{item['example']}\"",
                search_query=item.get("visual_keyword", item["word"]),
                fallback_color=colors[idx % len(colors)],
                filename=w_img_path
            )

            w_audio = AudioFileClip(w_audio_path)
            w_clip = (ImageClip(w_img_path)
                      .set_duration(w_audio.duration + 0.5)
                      .set_audio(w_audio)
                      .fx(vfx.fadein, 0.5)
                      .fx(vfx.fadeout, 0.5))
            video_clips.append(w_clip)

        combined_video = concatenate_videoclips(video_clips, method="compose")

        # 10% BGM కలపడం
        bgm_clip = get_bgm_clip(combined_video.duration)
        final_audio = CompositeAudioClip([combined_video.audio, bgm_clip])
        final_video = combined_video.set_audio(final_audio)

        final_video_path = f"/tmp/{session_id}_short.mp4"
        temp_files.append(final_video_path)

        final_video.write_videofile(
            final_video_path,
            fps=15,
            codec="libx264",
            audio_codec="aac",
            preset="ultrafast",
            logger=None
        )

        final_video.close()
        combined_video.close()
        bgm_clip.close()
        for c in video_clips:
            c.close()

        with open(final_video_path, "rb") as vf:
            video_base64 = base64.b64encode(vf.read()).decode("utf-8")

        return {
            "data": content_data,
            "video_base64": video_base64
        }

    finally:
        for f in temp_files:
            if os.path.exists(f):
                os.remove(f)
