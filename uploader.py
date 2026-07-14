import os
import json
import pickle
import time

from google_auth_oauthlib.flow import InstalledAppFlow
from googleapiclient.discovery import build
from googleapiclient.http import MediaFileUpload
from google.auth.transport.requests import Request
from googleapiclient.errors import HttpError

from config.settings import SHORTS_OUTPUT_DIR

SCOPES = ["https://www.googleapis.com/auth/youtube.upload"]


# ==========================================
# 🔐 AUTH
# ==========================================
def get_authenticated_service():
    creds = None

    if os.path.exists("token.pickle"):
        with open("token.pickle", "rb") as f:
            creds = pickle.load(f)

    if not creds or not creds.valid:
        if creds and creds.expired and creds.refresh_token:
            creds.refresh(Request())
        else:
            flow = InstalledAppFlow.from_client_secrets_file(
                "client_secret.json", SCOPES
            )
            creds = flow.run_local_server(port=0)

        with open("token.pickle", "wb") as f:
            pickle.dump(creds, f)

    return build("youtube", "v3", credentials=creds)


# ==========================================
# 🎯 UPLOAD FUNCTION
# ==========================================
def upload_video(youtube, video_path, metadata):

    title = metadata.get("title", "Amazing Short 🔥")[:60]
    description = metadata.get("description", "")

    raw_tags = metadata.get("hashtags", ["shorts"])

    hashtags = []
    for tag in raw_tags:
        if not tag.startswith("#"):
            tag = "#" + tag
        hashtags.append(tag)

    final_description = description + "\n\n" + " ".join(hashtags)

    if "#shorts" not in final_description.lower():
        final_description += " #shorts"

    request_body = {
        "snippet": {
            "title": title,
            "description": final_description,
            "tags": [tag.replace("#", "") for tag in hashtags],
            "categoryId": "22"
        },
        "status": {
            "privacyStatus": "private",
            "selfDeclaredMadeForKids": False
        }
    }

    media = MediaFileUpload(video_path, resumable=True)

    request = youtube.videos().insert(
        part="snippet,status",
        body=request_body,
        media_body=media
    )

    print(f"Uploading: {os.path.basename(video_path)}")

    response = request.execute()

    print("✅ Uploaded:", response["id"])


# ==========================================
# 📂 BULK UPLOADER (SMART VERSION)
# ==========================================
def upload_all_shorts():

    youtube = get_authenticated_service()

    files = os.listdir(SHORTS_OUTPUT_DIR)
    videos = [f for f in files if f.endswith(".mp4")]

    if not videos:
        print("No videos found.")
        return

    for video_file in videos:

        video_path = os.path.join(SHORTS_OUTPUT_DIR, video_file)

        json_file = video_file.replace(".mp4", ".json")
        json_path = os.path.join(SHORTS_OUTPUT_DIR, json_file)

        if not os.path.exists(json_path):
            print(f"Metadata missing for {video_file}, skipping.")
            continue

        with open(json_path, "r", encoding="utf-8") as f:
            metadata = json.load(f)

        try:
            upload_video(youtube, video_path, metadata)

            # ======================================
            # 🧹 DELETE FILES AFTER SUCCESS
            # ======================================
            os.remove(video_path)
            os.remove(json_path)

            print(f"🗑 Deleted local files: {video_file}")

            # small delay to reduce API pressure
            time.sleep(5)

        except HttpError as e:

            error_message = str(e)

            if "uploadLimitExceeded" in error_message:
                print("\n🚫 DAILY UPLOAD LIMIT HIT")
                print("👉 Stop now. Continue tomorrow automatically.")
                break

            elif "quotaExceeded" in error_message:
                print("\n🚫 API QUOTA EXCEEDED")
                print("👉 Try again tomorrow.")
                break

            else:
                print("❌ Upload failed:", error_message)
                continue


# ==========================================
# 🚀 RUN
# ==========================================
if __name__ == "__main__":
    upload_all_shorts() 