import os
from youtube_comment_downloader import YoutubeCommentDownloader
import pandas as pd

# pastikan folder ada
os.makedirs('data', exist_ok=True)

downloader = YoutubeCommentDownloader()

urls = [
    "https://www.youtube.com/shorts/s0jtN23SOzQ",
    "https://www.youtube.com/watch?v=B6pOyJR6UMs",
    "https://www.youtube.com/watch?v=0SllGK0kbaU",
    "https://www.youtube.com/watch?v=07TnYABFVXI"
]

all_comments = []

for url in urls:
    print("Ambil dari:", url)
    try:
        for comment in downloader.get_comments_from_url(url):
            all_comments.append([
                comment['text'],
                comment['time'],
                'YouTube'
            ])
    except Exception as e:
        print("Error di:", url)

df = pd.DataFrame(all_comments, columns=['komentar', 'timestamp', 'platform'])

df.to_csv('data/data_raw.csv', index=False)

print("Total komentar:", len(df))