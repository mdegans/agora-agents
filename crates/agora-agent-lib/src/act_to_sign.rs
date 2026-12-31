//! What the runner hands `agora-operator sign-act` on its standard input, for
//! an operator to sign: an act on one agent's saved history, with the reason
//! that is signed as a salted hash. The answer, on standard output, is the
//! act's [`ActProof`] as JSON.
//!
//! [`ActProof`]: agora_agentkit::state::acts::ActProof

use agora_agentkit::operator_security::challenge::BindingSalt;
use agora_agentkit::state::acts::{ActError, ActReason, StateAct};
use serde::{Deserialize, Serialize};

/// The program, and its command.
pub const PROGRAM: &str = "agora-operator";
pub const COMMAND: &str = "sign-act";

/// Private: the reason is in it. Never an argument, a file or a log line.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ActToSign {
    pub act: StateAct,
    pub reason: ActReason,
    pub salt: BindingSalt,
}

impl ActToSign {
    /// Whether it may be signed, and is about the reason beside it.
    pub fn check(&self) -> Result<(), ActError> {
        self.act.check()?;
        ActReason::new(self.reason.as_str())?;
        match self.reason.hash(&self.salt) == self.act.reason_sha256 {
            true => Ok(()),
            false => Err(ActError::AnotherReason),
        }
    }
}
