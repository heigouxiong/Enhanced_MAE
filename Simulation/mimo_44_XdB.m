% ======================================================================
%  MATLAB + QuaDRiGa | 3GPP TR 38.901 UMa NLOS CSI Generator
%  - v = 100 km/h, T_snap = 2000, dt = 0.5 ms (total 1 s)
%  - fc = 2.4 GHz, 12 RB (180 kHz) -> 2.16 MHz total
%  - BS: 4x2 UPA, dual-pol (ports colocated) -> 16 Tx ports
%  - UE: 1x4 ULA -> 4 Rx ports
%  - Output per TTI: 0_TTi.mat ... 1999_TTi.mat, H_t (12×4×16)
%  - Added: 10 dB SNR complex Gaussian noise on each H_t (configurable)
% ======================================================================

clear; clc;

%% 0) Global Settings
SEED = 20251102; rng(SEED,'twister');
OUT_DIR   = 'XXXXX'; % 
SAVE_REAL_IMAG_SPLIT = false; 
DO_PLOTS  = false; 

SCENARIO_ID = '3GPP_38.901_UMa_NLOS';
fc    = 2.4e9;            % 2.4 GHz
K_RB  = 64;               % 64 RB
RB_bw = 180e3;            % 180 kHz
BW_total = K_RB * RB_bw;  % 2.16 MHz

T_snap = 10000;            % snapshots
dt     = 0.5e-3;          % 0.5 ms
T_total= T_snap * dt;     % 1 s

speed_kmh = 100;  v_ms = speed_kmh/3.6;

BS_height_m = 25.0;
UE_height_m = 1.5;

% Antenna config
BS_Nh = 4; BS_Nv = 4;     % 4x4 UPA
BS_dual_pol = true;       % true -> 4*4*2=32 ports
BS_d_lambda = 0.5;        % 0.5 λ

UE_ports    = 1;          % 1x4 ULA
UE_d_lambda = 0.5;        % 0.5 λ

% ====== Noise config (add noise on H_t before saving) ======
ADD_NOISE = true;         
SNR_dB    = 10;           
USE_GLOBAL_POWER = false; 
% ===========================================================

%% 1) Derived/Print
c0 = 299792458; lambda = c0/fc;
fprintf('=== CONFIG SUMMARY ===\n');
fprintf('Scenario : %s\n', SCENARIO_ID);
fprintf('fc       : %.3f GHz | BW: %.2f MHz (%d RB @ 180 kHz)\n', fc/1e9, BW_total/1e6, K_RB);
fprintf('Time     : %d snaps @ %.1f ms = %.3f s | v = %.2f km/h\n', T_snap, dt*1e3, T_total, speed_kmh);

%% 2) QuaDRiGa Layout
sp = qd_simulation_parameters; sp.center_frequency = fc;

l  = qd_layout; l.simpar = sp;
l.no_tx = 1; l.no_rx = 1;
l.tx_position(3,1) = BS_height_m;
l.rx_position(3,1) = UE_height_m;

% ---- BS array (robust build) ----
d_bs = BS_d_lambda*lambda;
if BS_dual_pol
    BS_ports = 2*BS_Nh*BS_Nv;   % 16
else
    BS_ports = BS_Nh*BS_Nv;     % 8
end
bs = qd_arrayant('omni');                 
for n = 2:BS_ports, bs.copy_element(1,n); end
pos = zeros(3,BS_ports); idx=0;
for iv=0:BS_Nv-1
  for ih=0:BS_Nh-1
    idx=idx+1; pos(:,idx) = [ih*d_bs; iv*d_bs; 0];
    if BS_dual_pol, idx=idx+1; pos(:,idx) = [ih*d_bs; iv*d_bs; 0]; end
  end
end
bs.element_position = pos; l.tx_array = bs;

% ---- UE array (1×4 ULA) ----
d_ue = UE_d_lambda*lambda;
ue = qd_arrayant('omni');
for n=2:UE_ports, ue.copy_element(1,n); end
pos = zeros(3,UE_ports);
for i=0:UE_ports-1, pos(:,i+1) = [i*d_ue; 0; 0]; end
ue.element_position = pos; l.rx_array = ue;

%% 3) Mobility Track  
path_len = v_ms*T_total;
rx_track = qd_track('linear', path_len);
rx_track.set_speed(v_ms);
rx_track.initial_position = [ (rand-0.5)*10 ; (rand-0.5)*10 ; UE_height_m ];
rx_track.interpolate_positions(dt);
l.rx_track = rx_track;
l.set_scenario(SCENARIO_ID);

%% 4) Generate Channel 
ch = l.get_channels;

if ch(1).no_snap ~= T_snap
  t_new = (0:T_snap-1).' * dt;
  ch = ch.interpolate(t_new);
end

Hf = ch.fr(BW_total, K_RB);   % 返回 (Nr,Nt,K,T) 或 (Nr,Nt,T,K)

%(T, K, Nr, Nt) = (2000, 12, 4, 16)
dims = size(Hf); fprintf('Hf shape: [%s]\n', num2str(dims));
if numel(dims)==4 && dims(3)==K_RB && dims(4)==T_snap
  H = permute(Hf,[4,3,1,2]);     % (Nr,Nt,K,T) -> (T,K,Nr,Nt)
elseif numel(dims)==4 && dims(4)==K_RB && dims(3)==T_snap
  H = permute(Hf,[3,4,1,2]);     % (Nr,Nt,T,K) -> (T,K,Nr,Nt)
else
  error('Unexpected Hf shape, check size(Hf).');
end

assert(isequal(size(H), [T_snap, K_RB, UE_ports, BS_ports]), 'H size mismatch');

if DO_PLOTS
  t_ms = (0:T_snap-1)*dt*1e3; rb_mid = ceil(K_RB/2);
  figure('Name','|H| over time'); nplot=0;
  for rx=1:min(size(H,3),3)
    for tx=1:min(size(H,4),3)
      nplot=nplot+1; subplot(3,3,nplot);
      plot(t_ms, abs(squeeze(H(:,rb_mid,rx,tx)))); grid on;
      xlabel('Time (ms)'); ylabel('|H|'); title(sprintf('Rx%d-Tx%d',rx,tx));
    end
  end
end

%% 7) Save per-TTI files 
if ~exist(OUT_DIR,'dir'), mkdir(OUT_DIR); end

if ADD_NOISE && USE_GLOBAL_POWER
  Ps_all = mean(abs(H(:)).^2);     
  SNR_lin_g = 10^(SNR_dB/10);
  sigma2_g = Ps_all / SNR_lin_g;    
end

subc_spacing = BW_total / K_RB;                 % 180 kHz
freq_offsets_Hz = ((0:K_RB-1) - (K_RB-1)/2) * subc_spacing;

for t = 1:T_snap
  H_t = squeeze(H(t,:,:,:));   % (12, 4, 16)  [K, Nr, Nt]

  if ADD_NOISE
    if USE_GLOBAL_POWER
      sigma2 = sigma2_g;
    else
      Ps = mean(abs(H_t(:)).^2); 
      SNR_lin = 10^(SNR_dB/10);
      sigma2 = Ps / SNR_lin;
    end
    noise = sqrt(sigma2/2) * (randn(size(H_t)) + 1j*randn(size(H_t)));
    H_t = H_t + noise;
  end

  meta = struct();
  meta.tti_index        = t-1;              % 0..1999
  meta.center_frequency = fc;
  meta.K_RB             = K_RB;
  meta.RB_spacing_Hz    = RB_bw;
  meta.dt_s             = dt;
  meta.speed_kmh        = speed_kmh;
  meta.v_ms             = v_ms;
  meta.UE_ports         = UE_ports;
  meta.BS_ports         = BS_ports;
  meta.H_shape          = '(K, Nr, Nt) = (12, 4, 16)';
  meta.scenario         = SCENARIO_ID;
  meta.add_noise        = ADD_NOISE;
  meta.SNR_dB           = SNR_dB;
  meta.noise_model      = sprintf('AWGN on H_t (%s power)', ...
                                  ternary(USE_GLOBAL_POWER,'global-mean','per-TTI mean'));
  meta.subc_spacing_Hz  = subc_spacing;
  meta.freq_offsets_Hz  = freq_offsets_Hz;

  fname = fullfile(OUT_DIR, sprintf('%d_TTi.mat', t-1));
  if SAVE_REAL_IMAG_SPLIT
    H_real = real(H_t); H_imag = imag(H_t);
    save(fname,'H_real','H_imag','meta','-v7.3');
  else
    save(fname,'H_t','meta','-v7.3');
  end

  if mod(t,100)==0
    fprintf('Saved %d / %d TTI files\n', t, T_snap);
  end
end

fprintf('\n✅ Finished: %d TTI files saved to\n%s\n', T_snap, OUT_DIR);

%% --- small helper for inline ternary (for meta text) ---
function out = ternary(cond, a, b)
if cond, out = a; else, out = b; end
end



