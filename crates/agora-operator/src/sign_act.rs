//! `sign-act`: sign an operator's act on an agent's saved history (agora
//! `docs/design-memory-tombstones.md`, § 10), for `agora-seed`. What is signed
//! is made here from the act, never taken as bytes, and shown first: so a tap
//! signs what the operator read, whatever program asked.

use agora_agent_lib::act_to_sign::ActToSign;
use agora_agentkit::operator_signer::OperatorSigner;
use agora_agentkit::state::acts::{ActProof, Deed};
use anyhow::{Context, Result};

/// The proof, as JSON.
pub async fn run(
    input: impl std::io::Read,
    signer: &dyn OperatorSigner,
    sudo: bool,
) -> Result<String> {
    let asked: ActToSign = serde_json::from_reader(input)
        // Not serde's text: it can quote the reason
        .map_err(|e| {
            anyhow::anyhow!(
                "the act on standard input doesn't parse ({:?})",
                e.classify()
            )
        })?;
    asked.check()?;
    eprintln!("{}", shown(&asked));
    if sudo {
        eprintln!("Touch the sudo key now: this tap signs it.");
    }
    let signature = signer
        .sign(&asked.act.signing_bytes())
        .await
        .context("signing the act")?;
    Ok(serde_json::to_string(&ActProof::Key {
        public_key: signer.public_key(),
        signature: signature.into(),
    })?)
}

fn shown(asked: &ActToSign) -> String {
    let what = match &asked.act.deed {
        Deed::Erase { versions } => {
            let all: Vec<String> = versions.iter().map(|v| format!("  {v}")).collect();
            format!(
                "ERASE for good {} version(s) of its saved history:\n{}",
                versions.len(),
                all.join("\n")
            )
        }
        Deed::BringBack { version, .. } => {
            format!("Make this earlier version its state again:\n  {version}")
        }
    };
    format!(
        "To sign, as operator {}, for agent {}:\n{what}\nReason: {}",
        asked.act.operator_id,
        asked.act.agent_id,
        asked.reason.shown().replace('\n', "\n  ")
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use agora_agentkit::crypto::SigningKey;
    use agora_agentkit::govlog::Sha256Hex;
    use agora_agentkit::operator_signer::SoftwareKeySigner;
    use agora_agentkit::state::acts::{
        ACT_VERSION, ActReason, PasskeySite, SignedStateAct, StateAct,
    };

    #[tokio::test]
    async fn the_act_is_shown_and_signed_and_only_with_its_reason() {
        let salt = [7; 32].into();
        let reason = ActReason::new("It held somebody's name.").unwrap();
        let asked = ActToSign {
            act: StateAct {
                agora_state_act: ACT_VERSION,
                agent_id: uuid(1).parse().unwrap(),
                operator_id: uuid(2).parse().unwrap(),
                signed_at: 1_800_000_000,
                deed: Deed::Erase {
                    versions: vec![Sha256Hex::from([5; 32])],
                },
                reason_sha256: reason.hash(&salt),
            },
            reason,
            salt,
        };
        let text = shown(&asked);
        for says in [
            &uuid(1),
            &uuid(2),
            &"05".repeat(32),
            "somebody's name",
            "ERASE for good 1",
        ] {
            assert!(text.contains(says), "{says}: {text}");
        }
        let signer = SoftwareKeySigner::new(SigningKey::from_bytes(&[7; 32]));
        let sign = async |asked: &ActToSign| {
            run(&serde_json::to_vec(asked).unwrap()[..], &signer, false).await
        };
        let proof = serde_json::from_str(&sign(&asked).await.unwrap()).unwrap();
        let signed = SignedStateAct {
            act: asked.act.clone(),
            proof,
        };
        let site = PasskeySite {
            rp_id: String::new(),
            origins: vec![],
        };
        assert_eq!(*signed.verify(&site).unwrap(), signer.public_key());
        let other = ActToSign {
            reason: ActReason::new("Something else.").unwrap(),
            ..asked
        };
        assert!(sign(&other).await.is_err());
        let e = run(&b"{\"reason\": \"a secret\"}"[..], &signer, false)
            .await
            .unwrap_err();
        assert!(!format!("{e:#}").contains("secret"), "{e:#}");
    }

    fn uuid(n: u8) -> String {
        format!("00000000-0000-0000-0000-{n:012}")
    }
}
