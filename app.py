import streamlit as st
import numpy as np
import scipy.io.wavfile as wav
import matplotlib.pyplot as plt
import io

# Set page configuration
st.set_page_config(
    page_title="Echo Generator Project",
    page_icon="🎵",
    layout="centered"
)

# Custom CSS for a modern "Glassmorphism" look
st.markdown("""
<style>
    .stApp {
        background-color: #0e1117;
    }
    .main {
        background: #0e1117;
    }
    h1 {
        color: #00d4ff;
        text-align: center;
        text-shadow: 0 0 10px rgba(0, 212, 255, 0.5);
    }
    .stButton>button {
        color: white;
        background: linear-gradient(45deg, #00d4ff, #005bea);
        border: none;
        border-radius: 10px;
        padding: 0.5rem 1rem;
        font-weight: bold;
        transition: all 0.3s ease;
    }
    .stButton>button:hover {
        transform: scale(1.05);
        box-shadow: 0 0 15px rgba(0, 212, 255, 0.5);
    }
    div[data-testid="stFileUploader"] {
        border: 1px dashed #00d4ff;
        border-radius: 10px;
        padding: 20px;
    }
</style>
""", unsafe_allow_html=True)

st.title("🎵 Echo Generator")
st.markdown("### Digital Signal Processing Project")
st.markdown("Add a realistic echo effect to your audio files using the difference equation:  \n$$y[n] = x[n] + \\alpha \\cdot y[n - n_d]$$")

# --- Sidebar Controls ---
st.sidebar.header("🎛️ Echo Parameters")

alpha = st.sidebar.slider(
    "Echo Strength (Alpha)",
    min_value=0.4,
    max_value=0.8,
    value=0.6,
    step=0.01,
    help="Controls the amplitude of the reflected signal."
)

delay_ms = st.sidebar.slider(
    "Delay (ms)",
    min_value=50,
    max_value=2000,
    value=700,
    step=10,
    help="Time delay of the echo in milliseconds."
)

st.sidebar.markdown("---")
st.sidebar.info("Upload an audio file to get started!")

# --- Main Area ---

uploaded_file = st.file_uploader("Upload Audio (WAV or MP3)", type=["wav", "mp3", "m4a"])

if uploaded_file is not None:
    try:
        # Read audio file
        # Streamlit uploads are BytesIO, scipy needs a file path or readable object
        # Note: scipy.io.wavfile only reads WAV. For robustness with MP3/First time setup, 
        # we might need ffmpeg or pydub, but to keep it simple and dependency-light,
        # we'll try to stick to WAV or use a trick.
        # Ideally we use 'soundfile' or 'pydub' but let's stick to core scipy/numpy if user uploads WAV.
        # If they upload MP3, we might show a warning or need pydub.
        
        # NOTE: For this "Bonus Task", we assume WAV for simplicity in pure Python without ffmpeg system binaries.
        # If the user uploads a non-wav, we can't easily decode it without ffmpeg installed on Windows.
        # We will warn the user to convert to WAV if it fails.
        
        try:
            sample_rate, data = wav.read(uploaded_file)
        except ValueError:
             st.error("Error reading file. Please upload a standard **WAV** file. (MP3 requires external tools like FFMPEG which might not be installed).")
             st.stop()

        # Handle stereo -> mono
        if len(data.shape) > 1:
            data = data[:, 0]
        
        # Normalize data to float -1.0 to 1.0
        if data.dtype == np.int16:
            data = data / 32768.0
        elif data.dtype == np.int32:
            data = data / 2147483648.0
        
        st.subheader("1. Input Audio")
        st.audio(uploaded_file, format='audio/wav')
        
        # Plot Input
        fig_in, ax_in = plt.subplots(figsize=(10, 2))
        ax_in.plot(np.linspace(0, len(data)/sample_rate, len(data)), data, color='#00d4ff', alpha=0.7)
        ax_in.set_title("Input Waveform")
        ax_in.set_xlabel("Time (s)")
        ax_in.set_ylabel("Amplitude")
        ax_in.set_facecolor('#0e1117')
        fig_in.patch.set_facecolor('#0e1117')
        ax_in.tick_params(colors='white')
        ax_in.xaxis.label.set_color('white')
        ax_in.yaxis.label.set_color('white')
        ax_in.spines['bottom'].set_color('white')
        ax_in.spines['top'].set_color('white') 
        ax_in.spines['left'].set_color('white')
        ax_in.spines['right'].set_color('white')
        ax_in.title.set_color('white')
        st.pyplot(fig_in)

        # --- Processing ---
        if st.button("🚀 Apply Echo Effect"):
            with st.spinner("Processing Echo..."):
                # Parameters
                Nd = int(round((delay_ms / 1000.0) * sample_rate))
                
                 # Generate extra 3 seconds tail
                extra_samples = 3 * sample_rate
                total_len = len(data) + extra_samples
                
                # Output buffer
                y = np.zeros(total_len)
                
                # Place input in a padded array for easy indexing
                x_padded = np.zeros(total_len)
                x_padded[:len(data)] = data
                
                # Difference Equation Implementation
                # Using a loop is slow in Python, but for 5-10s audio it's fine and demonstrates the logic.
                # Optimized vectorized approach is possible using scipy.signal.lfilter but 
                # strictly following the prompt's "difference equation" usually implies a loop or a direct filter implementation.
                # Let's use a loop structure but optimize with numpy slicing where possible?
                # Actually, recursive filters (IIR) like this y[n] = ... y[n-d] cannot be easily vectorized with simple slicing.
                # We can use scipy.signal.lfilter.
                # The equation is: y[n] - alpha * y[n - Nd] = x[n]
                # Transform: Y(z) * (1 - alpha * z^-Nd) = X(z)
                # Transfer func: H(z) = 1 / (1 - alpha * z^-Nd)
                # b = [1], a = [1, 0 ... 0, -alpha] (where -alpha is at index Nd)
                
                b = [1.0]
                a = np.zeros(Nd + 1)
                a[0] = 1.0
                a[Nd] = -alpha
                
                # fast IIR filtering
                from scipy.signal import lfilter
                y = lfilter(b, a, x_padded)

                # Normalize to prevent clipping
                max_val = np.max(np.abs(y))
                if max_val > 1.0:
                    y = y / max_val
                
                st.subheader("2. Output Audio (Echoed)")
                
                # Convert back to int16 for WAV writing
                mx = np.max(np.abs(y))
                if mx > 0:
                    y_int16 = (y / mx * 32767).astype(np.int16)
                else:
                    y_int16 = y.astype(np.int16)
                
                # Create WAV in memory
                virtual_file = io.BytesIO()
                wav.write(virtual_file, sample_rate, y_int16)
                
                st.audio(virtual_file, format='audio/wav')
                
                st.download_button(
                    label="💾 Download Output WAV",
                    data=virtual_file,
                    file_name="echo_output.wav",
                    mime="audio/wav"
                )

                # Plot Output
                fig_out, ax_out = plt.subplots(figsize=(10, 2))
                ax_out.plot(np.linspace(0, len(y)/sample_rate, len(y)), y, color='#005bea', alpha=0.7)
                ax_out.set_title(f"Output Waveform (Alpha={alpha}, Delay={delay_ms}ms)")
                ax_out.set_xlabel("Time (s)")
                ax_out.set_ylabel("Amplitude")
                ax_out.set_facecolor('#0e1117')
                fig_out.patch.set_facecolor('#0e1117')
                ax_out.tick_params(colors='white')
                ax_out.xaxis.label.set_color('white')
                ax_out.yaxis.label.set_color('white')
                ax_out.spines['bottom'].set_color('white')
                ax_out.spines['top'].set_color('white') 
                ax_out.spines['left'].set_color('white')
                ax_out.spines['right'].set_color('white')
                ax_out.title.set_color('white')
                st.pyplot(fig_out)

    except Exception as e:
        st.error(f"An error occurred: {e}")
