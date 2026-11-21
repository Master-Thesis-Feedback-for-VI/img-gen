use std::{env, error::Error, ffi::OsString, io, path::Path, process::Stdio};

use serde::{Serialize, de::DeserializeOwned};
use tokio::{
    io::{AsyncBufRead, AsyncBufReadExt, AsyncWrite, AsyncWriteExt, BufReader},
    process::{Child, ChildStdin, ChildStdout, Command},
};

use super::{Region, detect_faces, detect_faces_in_people, load_detector};

pub(crate) const WORKER_ARG: &str = "--face-worker";

// face_id and the object detector each create a process-wide ONNX Runtime environment.
pub(crate) struct FaceWorker {
    child: Child,
    input: ChildStdin,
    output: BufReader<ChildStdout>,
}

impl FaceWorker {
    pub(crate) async fn start() -> Result<Self, Box<dyn Error>> {
        let mut child = Command::new(env::current_exe()?)
            .arg(WORKER_ARG)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .kill_on_drop(true)
            .spawn()?;
        let input = child.stdin.take().expect("worker stdin is piped");
        let mut output = BufReader::new(child.stdout.take().expect("worker stdout is piped"));
        read_reply::<()>(&mut output).await?;
        Ok(Self {
            child,
            input,
            output,
        })
    }

    pub(crate) async fn scan_image(&mut self, path: &Path) -> Result<(), Box<dyn Error>> {
        send_message(&mut self.input, path.as_os_str()).await?;
        read_reply(&mut self.output).await
    }

    pub(crate) async fn scan_people(
        &mut self,
        people: &[Region],
    ) -> Result<Vec<Region>, Box<dyn Error>> {
        send_message(&mut self.input, people).await?;
        read_reply(&mut self.output).await
    }

    pub(crate) async fn finish(self) -> Result<(), Box<dyn Error>> {
        let Self {
            mut child, input, ..
        } = self;
        drop(input);
        let status = child.wait().await?;
        if !status.success() {
            return Err(io::Error::other(format!("Face worker exited with {status}")).into());
        }
        Ok(())
    }
}

pub(crate) async fn run_worker(output_dir: &Path) -> Result<(), Box<dyn Error>> {
    let mut detector = load_detector(output_dir).await?;
    let mut input = BufReader::new(tokio::io::stdin());
    let mut output = tokio::io::stdout();
    send_message(&mut output, &()).await?;

    while let Some(path) = read_message::<OsString>(&mut input).await? {
        let image = image::open(Path::new(&path))?;
        let mut faces = detect_faces(&mut detector, &image)?;
        send_message(&mut output, &()).await?;

        let Some(people) = read_message::<Vec<Region>>(&mut input).await? else {
            break;
        };
        detect_faces_in_people(&mut detector, &image, &people, &mut faces)?;
        send_message(&mut output, &faces).await?;
    }
    Ok(())
}

async fn send_message<T: Serialize + ?Sized>(
    output: &mut (impl AsyncWrite + Unpin),
    value: &T,
) -> Result<(), Box<dyn Error>> {
    let mut bytes = serde_json::to_vec(value)?;
    bytes.push(b'\n');
    output.write_all(&bytes).await?;
    output.flush().await?;
    Ok(())
}

async fn read_message<T: DeserializeOwned>(
    input: &mut (impl AsyncBufRead + Unpin),
) -> Result<Option<T>, Box<dyn Error>> {
    let mut line = String::new();
    if input.read_line(&mut line).await? == 0 {
        return Ok(None);
    }
    Ok(Some(serde_json::from_str(&line)?))
}

async fn read_reply<T: DeserializeOwned>(
    output: &mut (impl AsyncBufRead + Unpin),
) -> Result<T, Box<dyn Error>> {
    read_message(output).await?.ok_or_else(|| {
        io::Error::new(
            io::ErrorKind::UnexpectedEof,
            "Face worker closed its output",
        )
        .into()
    })
}
