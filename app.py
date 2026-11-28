import streamlit as st
import tempfile
from pathlib import Path
import shutil
from engine import generate
st.set_page_config(page_title='AI Clipper',page_icon='🎬')
st.title('🎬 AI Clipper')
st.caption('Turn long videos into short clips')
url=st.text_input('Video URL')
video=st.file_uploader('Upload video',type=['mp4','mov','mkv'])
mode=st.selectbox('Video type',['Auto','Gaming','Podcast','Interview','Vlog'])
clips=st.slider('Number of clips',1,10,3)
duration=st.slider('Clip duration',20,90,30,5)
subs=st.checkbox('AI Subtitles',True)
if st.button('Generate Clips'):
    if not video and not url.startswith('https://'):
        st.error('Upload a video or enter an HTTPS URL.')
    else:
        try:
            with st.spinner('Analyzing and rendering on CPU…'):
                with tempfile.TemporaryDirectory() as tmp:
                    source=url
                    if video:
                        path=Path(tmp)/('source'+Path(video.name).suffix)
                        path.write_bytes(video.getbuffer())
                        source=str(path)
                    result=generate(source,clips,duration,mode,subs)
                old=st.session_state.get('result')
                st.session_state.result=result
                if old: shutil.rmtree(Path(old[0]).parent,ignore_errors=True)
        except Exception as exc:
            st.error(str(exc))
if 'result' in st.session_state:
    folder,archive,selected,kind=st.session_state.result
    st.success(f'{len(selected)} clips ready • {kind}')
    for i,(score,start,end) in enumerate(selected,1):
        p=Path(folder)/f'clip_{i}.mp4'
        st.write(f'Clip {i} — highlight score {score:.1f}/100')
        st.video(str(p))
        st.download_button(f'Download clip {i}',p.read_bytes(),p.name,'video/mp4',key=f'clip{i}')
    st.download_button('Download all clips',Path(archive).read_bytes(),'AI_Clips.zip','application/zip')
