import torch
from torch import nn

class ConvAutoencoder(nn.Module):
    """Autoencoder deterministico (denoiser) con vettore latente di 64 dimensioni."""
    def __init__(self, channels=32, latent_dim=64):
        """Build an encoder-decoder specialized to EuroSAT's 64x64 images."""
        # Inizializza il modulo e tutti i sotto-modelli neurali.
        super().__init__()
        # Encoder: riduce la risoluzione (stride 2) fino a un feature map 64x16x16.
        self.encoder = nn.Sequential(
            nn.Conv2d(3, channels, 3, 2, 1), nn.ReLU(),
            nn.Conv2d(channels, 64, 3, 2, 1), nn.ReLU(),
        )
        # Lo spazio latente ha `latent_dim` dimensioni (default: 64).
        self.to_latent = nn.Linear(64 * 16 * 16, latent_dim)
        self.from_latent = nn.Linear(latent_dim, 64 * 16 * 16)
        # Decoder: riemerge la risoluzione e produce un'immagine in [0, 1] con Sigmoid.
        self.decoder = nn.Sequential(
            nn.ConvTranspose2d(64, channels, 4, 2, 1), nn.ReLU(),
            nn.ConvTranspose2d(channels, 3, 4, 2, 1), nn.Sigmoid(),
        )

    def forward(self, x):
        """Mappa un batch rumoroso ``(N, 3, 64, 64)`` nella ricostruzione pulita."""
        # Passo completo: encoder -> appiattimento dei feature map -> bottleneck
        # latente -> decoder.
        h = self.encoder(x).flatten(1)
        return self.decoder(self.from_latent(self.to_latent(h)).view(-1, 64, 16, 16))

class SkipAutoencoder(nn.Module):
    """Autoencoder con skip connections (U-Net-lite) per il denoising.

    Le feature dell'encoder vengono riconcatenate al decoder, quindi i dettagli
    spaziali non devono essere compressi nel vettore latente. La skip a 16x16
    aggira il collo di bottiglia; quella opzionale a 32x32 recupera i bordi.
    """

    def __init__(self, channels=32, latent_dim=64, input_skip=True):
        """Costruisce encoder, collo di bottiglia e decoder con le skip."""
        super().__init__()
        # Flag che controlla la seconda skip a risoluzione 32x32.
        self.input_skip = input_skip
        # Encoder: 3x64x64 -> channels x 32x32 -> 64 x 16x16.
        self.encoder = nn.Sequential(
            nn.Conv2d(3, channels, 3, 2, 1), nn.ReLU(),
            nn.Conv2d(channels, 64, 3, 2, 1), nn.ReLU(),
        )
        # Bottleneck latente invariato rispetto a ConvAutoencoder (64 dimensioni).
        self.to_latent = nn.Linear(64 * 16 * 16, latent_dim)
        self.from_latent = nn.Linear(latent_dim, 64 * 16 * 16)
        # Skip principale: unisce le feature latenti (64) e quelle dell'encoder (64).
        self.bottleneck_fuse = nn.Sequential(nn.Conv2d(128, 64, 3, 1, 1), nn.ReLU())
        # Upsampling 16x16 -> 32x32.
        self.up = nn.ConvTranspose2d(64, channels, 4, 2, 1)
        # Skip opzionale a 32x32: canali del decoder + canali dell'encoder.
        self.mid_fuse = (
            nn.Sequential(nn.Conv2d(2 * channels, channels, 3, 1, 1), nn.ReLU())
            if input_skip else nn.ReLU()
        )
        # Upsampling 32x32 -> 64x64 e uscita in [0, 1].
        self.out = nn.ConvTranspose2d(channels, 3, 4, 2, 1)
        self.activation = nn.Sigmoid()

    def encode(self, x):
        """Restituisce le due feature map intermedie usate dalle skip."""
        # Applica i due blocchi convoluzionali dell'encoder separatamente per
        # conservare la mappa a 32x32 necessaria alla skip.
        first = self.encoder[0:2](x)
        second = self.encoder[2:4](first)
        return first, second

    def forward(self, x):
        """Mappa un batch rumoroso ``(N, 3, 64, 64)`` nella ricostruzione pulita."""
        shallow, deep = self.encode(x)
        # Latente -> mappa 64x16x16, poi concatenazione con la feature profonda.
        latent = self.from_latent(self.to_latent(deep.flatten(1))).view(-1, 64, 16, 16)
        y = self.bottleneck_fuse(torch.cat([latent, deep], dim=1))
        y = self.up(y)
        # Seconda skip (se attiva) seguita dal blocco di fusione.
        y = self.mid_fuse(torch.cat([y, shallow], dim=1) if self.input_skip else y)
        return self.activation(self.out(y))

class UNetAutoencoder(nn.Module):
    """U-Net-lite con tre livelli di skip, dal collo di bottiglia a 8x8.

    Rispetto a ``SkipAutoencoder`` aggiunge la skip a piena risoluzione
    (64x64) e un livello di discesa in piu': i dettagli fini arrivano al
    decoder senza passare ne' dal latente ne' dalle mappe a bassa risoluzione.
    """

    def __init__(self, channels=32, latent_dim=64):
        """Costruisce encoder a tre discese, bottleneck latente e decoder con skip."""
        super().__init__()
        # Encoder: 64x64 -> 32x32 -> 16x16 -> 8x8.
        self.enc1 = nn.Sequential(nn.Conv2d(3, channels, 3, 1, 1), nn.ReLU())
        self.enc2 = nn.Sequential(nn.Conv2d(channels, 2 * channels, 3, 2, 1), nn.ReLU())
        self.enc3 = nn.Sequential(nn.Conv2d(2 * channels, 4 * channels, 3, 2, 1), nn.ReLU())
        self.enc4 = nn.Sequential(nn.Conv2d(4 * channels, 4 * channels, 3, 2, 1), nn.ReLU())
        # Collo di bottiglia latente sulle mappe 4*channels x 8x8.
        self.to_latent = nn.Linear(4 * channels * 8 * 8, latent_dim)
        self.from_latent = nn.Linear(latent_dim, 4 * channels * 8 * 8)
        # Decoder con una fusione per ogni skip (16x16, 32x32, 64x64).
        self.up3 = nn.ConvTranspose2d(4 * channels, 2 * channels, 4, 2, 1)
        self.fuse3 = nn.Sequential(nn.Conv2d(4 * channels + 2 * channels, 2 * channels, 3, 1, 1), nn.ReLU())
        self.up2 = nn.ConvTranspose2d(2 * channels, channels, 4, 2, 1)
        self.fuse2 = nn.Sequential(nn.Conv2d(2 * channels + channels, channels, 3, 1, 1), nn.ReLU())
        self.up1 = nn.ConvTranspose2d(channels, channels, 4, 2, 1)
        self.fuse1 = nn.Sequential(nn.Conv2d(2 * channels, channels, 3, 1, 1), nn.ReLU())
        # Uscita in [0, 1].
        self.out = nn.Conv2d(channels, 3, 3, 1, 1)
        self.activation = nn.Sigmoid()

    def forward(self, x):
        """Ricostruisce un batch rumoroso ``(N, 3, 64, 64)``."""
        # Encoder con memorizzazione delle tre mappe usate dalle skip.
        skip1 = self.enc1(x)          # channels x 64x64
        skip2 = self.enc2(skip1)      # 2*channels x 32x32
        skip3 = self.enc3(skip2)      # 4*channels x 16x16
        deep = self.enc4(skip3)       # 4*channels x 8x8
        # Latente e ritorno alla mappa 8x8.
        width = self.enc4[0].out_channels
        latent = self.to_latent(deep.flatten(1))
        y = self.from_latent(latent).view(-1, width, 8, 8)
        # Decoder: ogni fusione concatena la skip alla mappa upsamplata.
        y = self.fuse3(torch.cat([self.up3(y), skip3], dim=1))
        y = self.fuse2(torch.cat([self.up2(y), skip2], dim=1))
        y = self.fuse1(torch.cat([self.up1(y), skip1], dim=1))
        return self.activation(self.out(y))


class ResidualSkipAutoencoder(SkipAutoencoder):
    """Autoencoder con skip che apprende il residuo invece dell'immagine.

    La rete stima il degrado ``r`` e restituisce ``x_hat = y - r``: il compito
    e' piu' facile (a rumore basso basta una correzione piccola) e l'errore di
    ricostruzione iniziale e' vicino alla baseline, non a un'immagine grigia.
    """

    def __init__(self, channels=32, latent_dim=64, input_skip=True):
        """Riusa l'architettura con skip ma sostituisce la sigmoid finale."""
        super().__init__(channels=channels, latent_dim=latent_dim, input_skip=input_skip)
        # L'uscita e' un residuo con segno: niente sigmoid.
        self.activation = nn.Identity()
        # Inizializzazione a zero dell'ultimo strato: all'inizio il residuo e'
        # nullo, quindi il modello parte esattamente dalla baseline rumorosa.
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)

    def forward(self, x):
        """Restituisce ``clamp(y - r, 0, 1)`` con ``r`` il residuo stimato."""
        residual = super().forward(x)
        return (x - residual).clamp(0.0, 1.0)


class ConvVAE(nn.Module):
    """VAE condizionato al denoising: l'ingresso e' rumoroso, il bersaglio pulito."""
    def __init__(self, latent_dim=64):
        """Build the conditional VAE encoder, latent distribution and decoder."""
        # Inizializza il modulo e tutti i sotto-modelli neurali.
        super().__init__()
        # Encoder: riduce la risoluzione fino a un feature map 64x16x16.
        self.encoder = nn.Sequential(nn.Conv2d(3, 32, 3, 2, 1), nn.ReLU(), nn.Conv2d(32, 64, 3, 2, 1), nn.ReLU())
        # Parametrizzazione della distribuzione latente (media e log-varianza).
        self.mu = nn.Linear(64 * 16 * 16, latent_dim)
        self.logvar = nn.Linear(64 * 16 * 16, latent_dim)
        self.expand = nn.Linear(latent_dim, 64 * 16 * 16)
        # Decoder: riemerge la risoluzione e ricostruisce l'immagine in [0, 1].
        self.decoder = nn.Sequential(nn.ConvTranspose2d(64, 32, 4, 2, 1), nn.ReLU(), nn.ConvTranspose2d(32, 3, 4, 2, 1), nn.Sigmoid())

    def forward(self, x, sample=True):
        """Ricostruisce ``x`` restituendo (ricostruzione, media, log-varianza).

        Con ``sample=False`` si usa la media del posterior, per metriche
        deterministiche in validazione e test; durante l'addestramento si usa il
        campione stocastico (reparameterization trick).
        """
        # Passo: encoder -> media e log-varianza della latente -> decoder.
        h = self.encoder(x).flatten(1)
        mu, logvar = self.mu(h), self.logvar(h)
        # z = mu + sigma * epsilon con sigma = exp(0.5 * logvar);
        # se sample e' False si usa la media mu come punto di fissaggio.
        z = mu + torch.exp(0.5 * logvar) * torch.randn_like(mu) if sample else mu
        reconstruction = self.decoder(self.expand(z).view(-1, 64, 16, 16))
        return reconstruction, mu, logvar


class SkipVAE(SkipAutoencoder):
    """VAE con le stesse skip di ae_skip32: differisce dall'AE solo per mu/logvar + KL."""
    def __init__(self, channels=32, latent_dim=64, input_skip=True):
        super().__init__(channels=channels, latent_dim=latent_dim, input_skip=input_skip)
        # to_latent e' sostituito dalle teste mu/logvar.
        del self.to_latent
        self.mu = nn.Linear(64 * 16 * 16, latent_dim)
        self.logvar = nn.Linear(64 * 16 * 16, latent_dim)

    def forward(self, x, sample=True):
        """Restituisce (ricostruzione, mu, logvar); con sample=False usa z=mu."""
        shallow, deep = self.encode(x)
        h = deep.flatten(1)
        mu, logvar = self.mu(h), self.logvar(h)
        z = mu + torch.exp(0.5 * logvar) * torch.randn_like(mu) if sample else mu
        latent = self.from_latent(z).view(-1, 64, 16, 16)
        y = self.up(self.bottleneck_fuse(torch.cat([latent, deep], dim=1)))
        y = self.mid_fuse(torch.cat([y, shallow], dim=1) if self.input_skip else y)
        return self.activation(self.out(y)), mu, logvar


# Architetture disponibili: nome -> costruttore. `ae`/`vae` sono quelle dello
# sweep originale; le altre sono varianti per la ricerca della miglior
# configurazione dell'autoencoder (piu' o meno capaci, con o senza skip).
ARCHS = {
    'ae': lambda: ConvAutoencoder(channels=32, latent_dim=64),
    'ae_skip': lambda: SkipAutoencoder(channels=32, latent_dim=64, input_skip=False),
    'ae_skip32': lambda: SkipAutoencoder(channels=32, latent_dim=64, input_skip=True),
    'ae_wide': lambda: ConvAutoencoder(channels=64, latent_dim=64),
    'ae_latent128': lambda: ConvAutoencoder(channels=32, latent_dim=128),
    # Secondo round: U-Net completa, skip allargate, residuo, latente ridotto.
    'ae_unet': lambda: UNetAutoencoder(channels=32, latent_dim=64),
    'ae_unet_wide': lambda: UNetAutoencoder(channels=64, latent_dim=64),
    'ae_skip32_wide': lambda: SkipAutoencoder(channels=64, latent_dim=64, input_skip=True),
    'ae_res': lambda: ResidualSkipAutoencoder(channels=32, latent_dim=64, input_skip=True),
    'ae_skip32_lat32': lambda: SkipAutoencoder(channels=32, latent_dim=32, input_skip=True),
    'ae_skip32_l1': lambda: SkipAutoencoder(channels=32, latent_dim=64, input_skip=True),
    'vae': lambda: ConvVAE(latent_dim=64),
    # VAE con le stesse skip di ae_skip32: confronto AE/VAE a parita' di architettura.
    'vae_skip32': lambda: SkipVAE(channels=32, latent_dim=64, input_skip=True),
}
# Famiglia di appartenenza: serve per il termine KL e per il confronto AE vs VAE.
ARCH_FAMILY = {name: ('vae' if name.startswith('vae') else 'ae') for name in ARCHS}
# Funzione di ricostruzione: quasi tutte MSE, la variante ``_l1`` usa L1.
ARCH_LOSS = {name: 'l1' if name.endswith('_l1') else 'mse' for name in ARCHS}


def build_model(name):
    """Crea il modello richiesto (``ae``, ``vae`` o una variante architetturale)."""
    if name not in ARCHS:
        raise ValueError(f"architettura sconosciuta {name!r}; disponibili: {', '.join(ARCHS)}")
    return ARCHS[name]()


def is_vae_arch(name):
    """True se l'architettura e' un VAE (loss con termine KL)."""
    return ARCH_FAMILY[name] == 'vae'


def count_parameters(model):
    """Numero di parametri addestrabili del modello."""
    return sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad)