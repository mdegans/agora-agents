//! `keygen`: a new Ed25519 key in `~/.config/agora/operator/<label>.key`
//! (hex, mode 600, beside the config file), and its public key as the portal's
//! "Add signing key" form takes it (64 hex digits).

use std::fmt::Write;
use std::os::unix::fs::{MetadataExt, OpenOptionsExt, PermissionsExt};
use std::path::{Path, PathBuf};

use agora_agentkit::crypto;
use agora_agentkit::ids::OperatorId;
use agora_agentkit::operator_signer::{OperatorSigner, sign_possession};
use anyhow::{Context, Result, bail};
use url::Url;
use zeroize::Zeroizing;

use crate::config::{self, OperatorConfig, SignerConfig};

/// Where the portal adds a key, under the server's URL
const CREDENTIALS_PAGE: &str = "agora/account/credentials";

pub async fn run(
    config_path: &Path,
    config: &mut OperatorConfig,
    label: &str,
    server: Option<&Url>,
    operator: Option<OperatorId>,
) -> Result<()> {
    // Beside the config: `~/.config/agora/operator/` unless `--config`
    // names another file
    let dir = config_path
        .parent()
        .filter(|d| !d.as_os_str().is_empty())
        .unwrap_or(Path::new("."));
    // Only the default directory is ours to tighten; one the user named is
    // theirs, and is refused rather than changed
    let default_dir = std::path::absolute(config::operator_dir()?)?;
    let may_tighten = std::path::absolute(dir)? == default_dir;
    let key_path = write_key(dir, label, may_tighten)?;
    let signer = SignerConfig::SoftwareKey(key_path.clone());
    let opened = signer.open().await?;
    let public = opened.public_key().to_hex();

    println!("Wrote {} (readable by you alone).", key_path.display());
    println!("Public key:\n\n    {public}\n");
    match operator {
        Some(operator) => println!("{}\n", proof(opened.as_ref(), operator).await?),
        None => println!(
            "The page also asks for a proof of possession: \
             `agora-operator prove --operator <your operator id>`.\n"
        ),
    }
    let page = server
        .or(config.server.as_ref())
        .and_then(|s| page_url(s).ok());
    match page {
        Some(page) => println!("Add it at {page} (label: {label})."),
        None => println!("Add it in the portal: Account, Signing keys (label: {label})."),
    }
    if config.signer.is_none() {
        config.signer = Some(signer);
        config::save(config_path, config)?;
        println!("The config now signs with it ({}).", config_path.display());
    } else {
        println!(
            "The config signs with another key; to use this one, \
             `agora-operator config --key-file {}`.",
            key_path.display()
        );
    }
    println!(
        "Then save the credential id the portal shows: \
         `agora-operator config --credential <id>`."
    );
    println!(
        "If your runner's configuration lists your keys (`[operator] public_keys`), add this one \
         there too: `agora-operator public-keys`."
    );
    Ok(())
}

/// The operator's public keys, for the runner's configuration: the config's,
/// its sudo key's, and those of the other key files beside it. One that can't
/// be read (a YubiKey that isn't there) is named in the text, never left out
/// in silence.
pub async fn public_keys(config_path: &Path, config: &OperatorConfig) -> Result<String> {
    let dir = config_path
        .parent()
        .filter(|d| !d.as_os_str().is_empty())
        .unwrap_or(Path::new("."));
    let mut all: Vec<(String, SignerConfig)> = Vec::new();
    if let Some(signer) = &config.signer {
        all.push(("the config's key".into(), signer.clone()));
    }
    if let Some(sudo) = &config.sudo {
        all.push(("the sudo key".into(), sudo.signer.clone()));
    }
    let mut files: Vec<PathBuf> = match std::fs::read_dir(dir) {
        Ok(files) => files.map(|f| Ok(f?.path())).collect::<Result<_>>()?,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Vec::new(),
        Err(e) => return Err(e).with_context(|| format!("listing {}", dir.display())),
    };
    files.retain(|f| f.extension().is_some_and(|x| x == "key"));
    files.sort();
    for file in files {
        let name = file.file_name().unwrap_or_default().to_string_lossy();
        all.push((name.into_owned(), SignerConfig::SoftwareKey(file.clone())));
    }
    let (mut keys, mut missing) = (Vec::<(String, String)>::new(), Vec::new());
    for (what, signer) in all {
        match signer.open().await {
            Ok(opened) => {
                let hex = opened.public_key().to_hex();
                if !keys.iter().any(|(known, _)| *known == hex) {
                    keys.push((hex, what));
                }
            }
            Err(e) => missing.push(format!("{what}: {e:#}")),
        }
    }
    if keys.is_empty() {
        bail!(
            "no key could be read{}{}",
            if missing.is_empty() { "" } else { ": " },
            missing.join("; ")
        );
    }
    let mut out = String::from(
        "# In the runner's configuration (`agora-seed --config`). Keep the lines of keys you no \
         longer use:\n# what they signed stands.\n[operator]\npublic_keys = [\n",
    );
    for (hex, what) in keys {
        writeln!(out, "    \"{hex}\", # {}", what.replace('\n', " "))?;
    }
    for why in missing {
        writeln!(
            out,
            "    # NOT READ, add it yourself: {}",
            why.replace('\n', " ")
        )?;
    }
    out.push_str("]\n");
    Ok(out)
}

/// A new key at `<dir>/<label>.key` (an absolute path), never over an
/// existing one, since a key already registered would be lost. Only in a
/// directory this user owns at 0700: one made here is made so. An existing
/// one open to others is tightened (and says so) only if `may_tighten`, for
/// the default directory; any other is refused, never chmodded
fn write_key(dir: &Path, label: &str, may_tighten: bool) -> Result<PathBuf> {
    let dir = std::path::absolute(dir)?;
    config::create_private_dir(&dir)?;
    let mode = std::fs::metadata(&dir)?.permissions().mode() & 0o7777;
    if mode & 0o077 != 0 && !may_tighten {
        bail!(
            "{} is open to others (mode {mode:04o}), so no key is written there: \
             `chmod 700 {}` it yourself, or choose another path",
            dir.display(),
            dir.display()
        );
    }
    if mode & 0o077 != 0 {
        std::fs::set_permissions(&dir, std::fs::Permissions::from_mode(0o700)).with_context(
            || {
                format!(
                    "{} is open to others (mode {mode:04o}) and can't be made 0700",
                    dir.display()
                )
            },
        )?;
        eprintln!(
            "Tightened {} from {mode:04o} to 0700: keys are kept only where no one else can \
             look.",
            dir.display()
        );
    }
    let path = dir.join(format!("{label}.key"));
    let (key, _) = crypto::generate_keypair();
    let hex = Zeroizing::new(crypto::signing_key_to_hex(&key));
    let mut file = std::fs::OpenOptions::new()
        .write(true)
        .create_new(true)
        .mode(0o600)
        .open(&path)
        .map_err(|e| match e.kind() {
            std::io::ErrorKind::AlreadyExists => anyhow::anyhow!(
                "{} exists: choose another --label (a key is never overwritten)",
                path.display()
            ),
            _ => anyhow::Error::new(e).context(format!("writing {}", path.display())),
        })?;
    // The directory must be this user's: the file just made is, by its uid
    let dir_meta = std::fs::metadata(&dir)?;
    if dir_meta.uid() != file.metadata()?.uid() || dir_meta.permissions().mode() & 0o077 != 0 {
        drop(file);
        std::fs::remove_file(&path)?;
        bail!(
            "{} is not a directory you own at 0700; keys are written only to one",
            dir.display()
        );
    }
    use std::io::Write as _;
    writeln!(file, "{}", hex.as_str()).with_context(|| format!("writing {}", path.display()))?;
    file.sync_all()?;
    Ok(path)
}

/// The proof of possession the portal's "Add signing key" page asks for:
/// `signer`'s signature over agentkit's `credential_possession_bytes` for
/// `operator`, in hex
pub async fn proof(signer: &dyn OperatorSigner, operator: OperatorId) -> Result<String> {
    let signature = sign_possession(signer, operator).await?;
    Ok(format!(
        "Proof of possession (for operator {operator}):\n\n    {}",
        signature.to_hex()
    ))
}

pub fn page_url(server: &Url) -> Result<Url> {
    let mut base = server.clone();
    if !base.path().ends_with('/') {
        let path = format!("{}/", base.path());
        base.set_path(&path);
    }
    Ok(base.join(CREDENTIALS_PAGE)?)
}

/// The config as `config` shows it: never the key, only its file and
/// public key
pub async fn describe(path: &Path, config: &OperatorConfig) -> String {
    let mut out = format!("Config: {}\n", path.display());
    let unset = "(not set)";
    let _ = writeln!(
        out,
        "  server:         {}",
        config.server.as_ref().map_or(unset.into(), Url::to_string)
    );
    let _ = writeln!(
        out,
        "  credential:     {}",
        config.credential.map_or(unset.into(), |c| c.to_string())
    );
    match &config.signer {
        None => {
            let _ = writeln!(out, "  key:            {unset}");
        }
        Some(signer @ SignerConfig::SoftwareKey(file)) => {
            let _ = writeln!(out, "  key:            software key {}", file.display());
            let public = match signer.open().await {
                Ok(s) => s.public_key().to_hex(),
                Err(e) => format!("(unreadable: {e:#})"),
            };
            let _ = writeln!(out, "  public key:     {public}");
        }
        // The device isn't opened just to describe the config: `yubikey
        // info` reads it
        #[cfg(feature = "yubikey")]
        Some(SignerConfig::Yubikey {
            slot,
            pin_file,
            serial,
        }) => {
            let device = serial.map_or("the connected YubiKey".to_owned(), |s| {
                format!("YubiKey {s}")
            });
            let _ = writeln!(
                out,
                "  key:            {device}, PIV slot {slot} (PIN from {})",
                pin_file.display()
            );
        }
    }
    if config.server.is_none() {
        out.push_str("Set the server with `agora-operator config --server URL`.\n");
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn scratch(name: &str) -> PathBuf {
        let dir =
            std::env::temp_dir().join(format!("agora-operator-test-{name}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        dir
    }

    #[tokio::test]
    async fn a_key_is_written_once_readable_by_its_owner_alone() {
        let dir = scratch("keygen");
        let path = write_key(&dir, "laptop", false).unwrap();
        assert_eq!(path, std::path::absolute(dir.join("laptop.key")).unwrap());
        let mode = std::fs::metadata(&path).unwrap().permissions().mode();
        assert_eq!(mode & 0o777, 0o600);
        let dir_mode = std::fs::metadata(&dir).unwrap().permissions().mode();
        assert_eq!(dir_mode & 0o777, 0o700);
        // It opens as the signer the CLI signs with
        let signer = SignerConfig::SoftwareKey(path.clone())
            .open()
            .await
            .unwrap();
        assert_eq!(signer.public_key().to_hex().len(), 64);
        // and is never overwritten
        let before = std::fs::read(&path).unwrap();
        let err = write_key(&dir, "laptop", false).unwrap_err();
        assert!(err.to_string().contains("never overwritten"), "{err}");
        assert_eq!(std::fs::read(&path).unwrap(), before);
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn an_open_directory_is_tightened_and_the_path_is_absolute() {
        let dir = scratch("open-dir");
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::set_permissions(&dir, std::fs::Permissions::from_mode(0o755)).unwrap();
        // A directory the user named is refused, and left as it was
        let err = write_key(&dir, "k", false).unwrap_err().to_string();
        assert!(err.contains("chmod 700"), "{err}");
        let mode = std::fs::metadata(&dir).unwrap().permissions().mode();
        assert_eq!(mode & 0o777, 0o755);
        assert!(!dir.join("k.key").exists());
        // The default directory is tightened
        let path = write_key(&dir, "k", true).unwrap();
        let mode = std::fs::metadata(&dir).unwrap().permissions().mode();
        assert_eq!(mode & 0o777, 0o700);
        assert!(path.is_absolute());
        std::fs::remove_dir_all(&dir).unwrap();

        // A relative directory is stored absolute
        let rel = PathBuf::from(format!(".agora-operator-test-rel-{}", std::process::id()));
        let path = write_key(&rel, "k", false).unwrap();
        assert!(path.is_absolute(), "{}", path.display());
        assert_eq!(path, std::path::absolute(rel.join("k.key")).unwrap());
        std::fs::remove_dir_all(&rel).unwrap();
    }

    /// The proof is the key's signature over agentkit's challenge bytes,
    /// and verifies for that operator only
    #[tokio::test]
    async fn the_proof_signs_the_portals_challenge() {
        use agora_agentkit::operator_signer::{
            OperatorSignature, SoftwareKeySigner, verify_possession,
        };
        use agora_agentkit::signing::operator_request::credential_possession_bytes;
        let signer = SoftwareKeySigner::new(crypto::SigningKey::from_bytes(&[7; 32]));
        let operator: OperatorId = "11111111-1111-4111-8111-111111111111".parse().unwrap();
        let text = proof(&signer, operator).await.unwrap();
        let hex = text.split_whitespace().last().unwrap();
        let expected = signer
            .sign(&credential_possession_bytes(operator, &signer.public_key()))
            .await
            .unwrap();
        assert_eq!(hex, expected.to_hex());
        let bytes: [u8; 64] = ::hex::decode(hex).unwrap().try_into().unwrap();
        let signature = OperatorSignature::Ed25519(crypto::Signature::from_bytes(&bytes));
        assert!(verify_possession(&signer.public_key(), operator, &signature).is_ok());
        assert!(verify_possession(&signer.public_key(), OperatorId::new(), &signature).is_err());
    }

    #[test]
    fn the_portal_page_is_under_the_server() {
        let page = |s: &str| page_url(&s.parse().unwrap()).unwrap().to_string();
        assert_eq!(
            page("http://localhost:8099"),
            "http://localhost:8099/agora/account/credentials"
        );
        assert_eq!(
            page("https://example.org/"),
            "https://example.org/agora/account/credentials"
        );
    }

    /// Every key, old ones too, each once, in the form the runner reads.
    #[tokio::test]
    async fn the_public_keys_are_printed_for_the_runner() {
        #[derive(serde::Deserialize)]
        struct Runner {
            operator: Keys,
        }
        #[derive(serde::Deserialize)]
        struct Keys {
            public_keys: Vec<String>,
        }
        let dir = scratch("public-keys");
        let config_path = dir.join("config.toml");
        let nothing = public_keys(&config_path, &OperatorConfig::default()).await;
        assert!(nothing.is_err());
        let now = write_key(&dir, "now", false).unwrap();
        let old = write_key(&dir, "old", false).unwrap();
        let gone = dir.join("elsewhere/gone.key");
        let config = OperatorConfig {
            signer: Some(SignerConfig::SoftwareKey(now.clone())),
            sudo: Some(config::SudoConfig {
                credential: agora_agentkit::ids::OperatorCredentialId::new(),
                signer: SignerConfig::SoftwareKey(gone),
            }),
            ..OperatorConfig::default()
        };
        let text = public_keys(&config_path, &config).await.unwrap();
        let read: Runner = toml::from_str(&text).unwrap();
        let mut expected = Vec::new();
        for file in [now, old] {
            let signer = SignerConfig::SoftwareKey(file.clone())
                .open()
                .await
                .unwrap();
            expected.push(signer.public_key().to_hex());
            let secret = std::fs::read_to_string(&file).unwrap();
            assert!(!text.contains(secret.trim()));
        }
        assert_eq!(read.operator.public_keys, expected);
        assert!(
            text.contains("NOT READ, add it yourself: the sudo key"),
            "{text}"
        );
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[tokio::test]
    async fn describe_never_prints_the_key() {
        let dir = scratch("describe");
        let path = write_key(&dir, "k", false).unwrap();
        let secret = std::fs::read_to_string(&path).unwrap();
        let config = OperatorConfig {
            signer: Some(SignerConfig::SoftwareKey(path)),
            ..OperatorConfig::default()
        };
        let text = describe(&dir.join("config.toml"), &config).await;
        assert!(!text.contains(secret.trim()), "{text}");
        assert!(text.contains("public key:"), "{text}");
        std::fs::remove_dir_all(&dir).unwrap();
    }
}
