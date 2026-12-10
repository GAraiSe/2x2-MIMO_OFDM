"""Module kênh (thành viên 3): Rayleigh đa đường 2x2 + AWGN.  main.py dùng: from channel import rayleigh_awgn_channel"""
# Code: file __init__.py biến thư mục channel/ thành một package Python, để main.py viết được
#       "from channel import rayleigh_awgn_channel". Mỗi dòng dưới đưa 1 nhóm hàm ra ngoài package.

# Code: profile kênh (PDP) và tương quan tần số lý thuyết.
from .channel_profiles import PROFILES, get_profile, adjacent_corr
# Code: sinh kênh Rayleigh 2x2 và đổi đáp ứng xung -> đáp ứng tần số.
from .rayleigh_mimo_channel import rayleigh_mimo_channel, freq_response
# Code: quy đổi Eb/N0 -> N0 và sinh nhiễu AWGN.
from .awgn import ebn0_to_n0, awgn
# Code: cho tín hiệu qua kênh ở miền tần số / miền thời gian.
from .apply_channel import channel_freq, channel_time
# Code: hàm kênh hoàn chỉnh theo giao diện main.py.
from .rayleigh_awgn_channel import rayleigh_awgn_channel
