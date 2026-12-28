#!/usr/bin/python3
# coding=utf-8

#   Copyright 2024 EPAM Systems
#
#   Licensed under the Apache License, Version 2.0 (the "License");
#   you may not use this file except in compliance with the License.
#   You may obtain a copy of the License at
#
#       http://www.apache.org/licenses/LICENSE-2.0
#
#   Unless required by applicable law or agreed to in writing, software
#   distributed under the License is distributed on an "AS IS" BASIS,
#   WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
#   See the License for the specific language governing permissions and
#   limitations under the License.

""" Module """

from copy import deepcopy
import hashlib
import importlib
import os
import shutil
import sys
import tempfile
import urllib.request
import zipfile

from pylon.core.tools import log  # pylint: disable=E0611,E0401
from pylon.core.tools import module  # pylint: disable=E0611,E0401

import arbiter  # pylint: disable=E0401

from tools import worker_core  # pylint: disable=E0401


SPACY_MODEL_NAME = "en_core_web_sm"
SPACY_MODEL_DOWNLOAD_TIMEOUT = 120


def _spacy_model_pin():
    # Unstructured owns the pin; reading it keeps our install in lockstep with its upgrades
    from unstructured.nlp.tokenize import (  # pylint: disable=C0415,E0401
        _SPACY_MODEL_SHA256,
        _SPACY_MODEL_URL,
        _SPACY_MODEL_VERSION,
    )
    return _SPACY_MODEL_VERSION, _SPACY_MODEL_URL, _SPACY_MODEL_SHA256


def _has_spacy_model(spacy_target, version):
    versioned = f"{SPACY_MODEL_NAME}-{version}"
    return os.path.isdir(os.path.join(spacy_target, f"{versioned}.dist-info")) and \
        os.path.exists(os.path.join(spacy_target, SPACY_MODEL_NAME, versioned, "config.cfg"))


def _remove_spacy_model(spacy_target):
    for item in os.listdir(spacy_target):
        if item.startswith(SPACY_MODEL_NAME):
            path = os.path.join(spacy_target, item)
            if os.path.isdir(path):
                shutil.rmtree(path)
            else:
                os.remove(path)


def _download_spacy_model(spacy_target, url, sha256):
    # A pure-python wheel unzipped onto sys.path is a complete install
    with tempfile.TemporaryDirectory(dir=spacy_target) as tmp:
        wheel_path = os.path.join(tmp, "model.whl")
        with urllib.request.urlopen(url, timeout=SPACY_MODEL_DOWNLOAD_TIMEOUT) as response:
            with open(wheel_path, "wb") as wheel_file:
                shutil.copyfileobj(response, wheel_file)
        #
        with open(wheel_path, "rb") as wheel_file:
            digest = hashlib.sha256(wheel_file.read()).hexdigest()
        if digest != sha256:
            raise RuntimeError(f"Hash mismatch for {SPACY_MODEL_NAME}: expected {sha256}, got {digest}")
        #
        with zipfile.ZipFile(wheel_path) as wheel_zip:
            wheel_zip.extractall(spacy_target)


def _install_spacy_bundle(spacy_target, version):
    from tools import this  # pylint: disable=E0401,C0415
    # Staged: a resolver may hand back a different asset, so adopt only a valid model
    with tempfile.TemporaryDirectory(dir=spacy_target) as staging:
        this.for_module("bootstrap").module.get_bundle(
            f"{SPACY_MODEL_NAME}-{version}.tar.gz",
            install_needed=lambda *_args, **_kwargs: not _has_spacy_model(spacy_target, version),
            processing="tar_extract",
            extract_target=staging,
            extract_cleanup=False,
        )
        if not _has_spacy_model(staging, version):
            raise RuntimeError(f"bundle does not contain {SPACY_MODEL_NAME} {version}")
        for item in os.listdir(staging):
            if item.startswith(SPACY_MODEL_NAME):
                shutil.move(os.path.join(staging, item), os.path.join(spacy_target, item))


def _prepare_spacy_model(spacy_target):
    """Install the spaCy model onto the data volume: Unstructured would target read-only site-packages."""
    os.makedirs(spacy_target, exist_ok=True)
    if spacy_target not in sys.path:
        sys.path.insert(0, spacy_target)
    #
    version, url, sha256 = _spacy_model_pin()
    if _has_spacy_model(spacy_target, version):
        log.info("spaCy model %s %s is present in %s", SPACY_MODEL_NAME, version, spacy_target)
        return
    #
    _remove_spacy_model(spacy_target)
    try:
        _install_spacy_bundle(spacy_target, version)
    except Exception as exc:  # pylint: disable=W0718
        log.warning("spaCy model bundle unavailable (%s); falling back to pinned wheel", exc)
        _remove_spacy_model(spacy_target)
    #
    if not _has_spacy_model(spacy_target, version):
        log.info("Downloading spaCy model %s %s into %s", SPACY_MODEL_NAME, version, spacy_target)
        _download_spacy_model(spacy_target, url, sha256)
    importlib.invalidate_caches()
    if not _has_spacy_model(spacy_target, version):
        raise RuntimeError(f"spaCy model {SPACY_MODEL_NAME} {version} missing after install")
    log.info("Installed spaCy model %s %s into %s", SPACY_MODEL_NAME, version, spacy_target)


def _preload_llm_client_modules():
    """Import what the first ChatOpenAI loads lazily, so forked agent tasks inherit it.

    Agent tasks fork from this process and exit after one run. langchain_openai reaches
    `openai.resources` (~550 modules) through the client's lazy `.chat`, and
    httpx pulls in `httpcore` when it builds a transport, so every task paid both again.
    Module imports only: no client, connection pool or credentials exist before the fork.
    """
    try:
        import openai.resources  # pylint: disable=C0415,W0611,E0401
        import httpcore  # pylint: disable=C0415,W0611,E0401
    except Exception:  # pylint: disable=W0718
        log.exception("Failed to preload LLM client modules; agent tasks will import them lazily")


def _preload_unstructured_nlp_model(spacy_target):
    """Warm the pinned NLP model without making startup depend on GitHub."""
    try:
        from elitea_sdk.runtime.langchain.tools.utils import (  # pylint: disable=C0415
            preload_unstructured_nlp_model,
        )

        _prepare_spacy_model(spacy_target)
        log.info("Preloading Unstructured NLP model")
        preload_unstructured_nlp_model()
        log.info("Unstructured NLP model is ready")
    except Exception:  # pylint: disable=W0718
        # The SDK indexing entry point retries this preload before document
        # processing, so a transient download failure must not disable the
        # worker.
        log.exception(
            "Failed to preload Unstructured NLP model; "
            "indexing will retry on demand"
        )


class Module(module.ModuleModel):  # pylint: disable=R0902
    """ Pylon module """

    def __init__(self, context, descriptor):
        self.context = context
        self.descriptor = descriptor
        #
        self.agent_event_node = None
        self.agent_task_node = None
        self._capabilities_heartbeat_stop = None
        self.governed_event_node = None
        self.governed_task_node = None
        #
        self.index_event_node = None
        self.index_maintenance_task_node = None
        self.index_task_node = None
        self.index_task_queue = None
        self.index_task_queue_proxy = None
        #
        self.toolkit_validators = None
        self._mcp_servers_snapshot = deepcopy(
            self.descriptor.config.get("mcp_servers", {}) or {}
        )

    def preload(self):
        """ Preload handler """
        log.debug("Preloading bundles")
        #
        # nltk_data no longer holds NLTK corpora; it stays as the base dir for the sandbox
        nltk_data_target = self.descriptor.config.get("nltk_data", None)
        #
        sandbox_base = self.descriptor.config.get(
            "sandbox_base",
            os.path.join(nltk_data_target, "sandbox")
        )
        #
        os.makedirs(sandbox_base, exist_ok=True)
        #
        sandbox_deno_cache = os.path.join(sandbox_base, ".deno_dir")
        #
        os.makedirs(sandbox_deno_cache, exist_ok=True)
        #
        sandbox_deno = os.path.join(sandbox_base, "bin", "deno")
        #
        try:
            from tools import this  # pylint: disable=E0401,C0415
            #
            def _install_needed(*_args, **_kwargs):
                try:
                    return not os.path.exists(sandbox_deno)
                except:  # pylint: disable=W0702
                    return True
            #
            this.for_module("bootstrap").module.get_bundle(
                "deno-pyodide-sandbox.tar.gz",
                install_needed=_install_needed,
                processing="tar_extract",
                extract_target=sandbox_base,
                extract_cleanup=False,
            )
        except:  # pylint: disable=W0702
            pass

    def init(self):  # pylint: disable=R0915
        """ Init module """
        # Configure SDK dev reload mode from config (can also be set via ELITEA_SDK_DEV_RELOAD env var)
        if self.descriptor.config.get("sdk_dev_reload", False):
            from .utils.funcs import set_dev_reload_enabled
            set_dev_reload_enabled(True)
            log.info("SDK dev reload mode ENABLED - SDK modules will be reloaded on each call")
        # Pyodide sandbox (pre-script)
        sandbox_base = self.descriptor.config.get(
            "sandbox_base",
            os.path.join(
                self.descriptor.config.get("nltk_data", "/tmp"),
                "sandbox"
            )
        )
        #
        os.makedirs(sandbox_base, exist_ok=True)
        os.environ["SANDBOX_BASE"] = sandbox_base
        #
        sandbox_deno_cache = os.path.join(sandbox_base, ".deno_dir")
        #
        os.makedirs(sandbox_deno_cache, exist_ok=True)
        os.environ["DENO_DIR"] = sandbox_deno_cache
        #
        sandbox_bin = os.path.join(sandbox_base, "bin")
        #
        environ_path = os.environ.get("PATH", None)
        if not environ_path:
            environ_path = os.defpath
        #
        new_path = [sandbox_bin]
        new_path.extend(environ_path.split(os.pathsep))
        #
        os.environ["PATH"] = os.pathsep.join(new_path)
        #
        sandbox_deno = os.path.join(sandbox_base, "bin", "deno")
        #
        try:
            from tools import this  # pylint: disable=E0401,C0415
            #
            def _install_needed(*_args, **_kwargs):
                try:
                    return not os.path.exists(sandbox_deno)
                except:  # pylint: disable=W0702
                    return True
            #
            this.for_module("bootstrap").module.get_bundle(
                "deno-pyodide-sandbox.tar.gz",
                install_needed=_install_needed,
                processing="tar_extract",
                extract_target=sandbox_base,
                extract_cleanup=False,
            )
        except:  # pylint: disable=W0702
            pass
        # Init
        self.descriptor.init_all()
        # Pyodide sandbox - set entrypoint via environment variable
        sandbox_entrypoint = os.path.join(self.descriptor.path, "data", "sandbox", "main.js")
        os.environ["PYODIDE_SANDBOX_PKG"] = sandbox_entrypoint
        self._sandbox_base = sandbox_base
        self._sandbox_entrypoint = sandbox_entrypoint
        # Indexer: spaCy model sits next to the sandbox on the data volume by default
        spacy_target = self.descriptor.config.get("spacy_data", None) or os.path.join(
            os.path.dirname(self.descriptor.config.get("nltk_data", "/tmp/nltk_data")),
            "spacy",
        )
        _preload_unstructured_nlp_model(spacy_target)
        #
        for key, value in self.descriptor.config.get("env_vars", {}).items():
            os.environ[key] = value
        #
        self._apply_pyodide_snapshot()
        self._apply_sandbox_client_bridge()
        self._apply_sandbox_allowed_hosts()
        #
        try:
            from langchain_core.globals import set_verbose  # pylint: disable=C0415,E0401
            set_verbose(False)
        except:  # pylint: disable=W0702
            pass  # allow to fail
        #
        # Configure toolkit security guardrails from config (live-reloadable via reconfig)
        self._apply_toolkit_security()
        # Configure the input guardrail (#6886) from config (live-reloadable via reconfig)
        self._apply_input_guardrail()
        # Configure tool-result bounds from config (live-reloadable via reconfig)
        self._apply_tool_result_limits()
        # Registered before the task nodes so every forked agent run inherits the backend
        self._configure_mcp_discovery_cache()
        #
        if self.descriptor.config.get("worker_enabled", True):
            # The pgvector warm thread imports this client before the first fork.
            # Finish module initialization now so children cannot inherit a
            # partially initialized class; client instances stay execution-local.
            from elitea_sdk.runtime.clients.client import EliteAClient  # pylint: disable=C0415,E0401
            _ = EliteAClient
            _preload_llm_client_modules()
            # Imported here, not at module scope: module.py is loaded standalone in tests.
            from .utils.envelope_guard import (  # pylint: disable=C0415
                CAPABILITIES_REQUEST_EVENT, DEFAULT_HEARTBEAT_S,
                envelope_task_approver, start_capability_heartbeat,
            )
            # Agent prereqs
            self.agent_event_node = worker_core.event_node.clone()
            self.agent_event_node.start()
            #
            self.agent_task_node = arbiter.TaskNode(
                self.agent_event_node,
                pool="agents",
                # Declines tasks whose envelope this worker cannot honour (C-1009, #6940)
                task_approver=envelope_task_approver(),
                task_limit=self.descriptor.config.get(
                    "agents_task_limit", None
                ),
                ident_prefix="agents_",
                multiprocessing_context=self.descriptor.config.get(
                    "agents_multiprocessing_context", "fork"
                ),
                kill_on_stop=True,
                task_retention_period=3600,
                housekeeping_interval=60,
                thread_scan_interval=0.1,
                start_max_wait=3,
                query_wait=3,
                watcher_max_wait=3,
                stop_node_task_wait=3,
                result_max_wait=3,
                tmp_path=worker_core.tasknode_tmp,
                result_transport=self.descriptor.config.get(
                    "agents_result_transport", "files"
                ),
            )
            self.agent_task_node.start()
            # Governed credential probes (C-1009 WP-1D, #6946): own pool, off by default.
            # Started before the first capability announce below so that one carries it.
            self._init_governed_ops()
            # Advertise capabilities: answer requests, and re-announce within Main's TTL
            self.agent_event_node.subscribe(
                CAPABILITIES_REQUEST_EVENT, self.task_node_capabilities_request
            )
            self._capabilities_heartbeat_stop = start_capability_heartbeat(
                lambda: self.task_node_capabilities_request(None, None),
                self.descriptor.config.get("task_capabilities_heartbeat_s", DEFAULT_HEARTBEAT_S),
            )
            # Index prereqs
            self.index_event_node = worker_core.event_node.clone()
            self.index_event_node.start()
            #
            self.index_maintenance_task_node = arbiter.TaskNode(
                self.index_event_node,
                pool="index_maintenance",
                task_limit=None,
                start_attempts=1,
                ident_prefix="index_maintenance_worker_",
                multiprocessing_context="fork",
                kill_on_stop=True,
                task_retention_period=3600,
                housekeeping_interval=60,
                start_max_wait=3,
                query_wait=3,
                watcher_max_wait=3,
                stop_node_task_wait=3,
                result_max_wait=3,
                tmp_path=worker_core.tasknode_tmp,
                result_transport="files",
            )
            self.index_maintenance_task_node.start()
            #
            index_task_limit = self.descriptor.config.get(
                "index_task_limit", int(worker_core.task_node_heavy.task_limit / 2)
            )
            log.debug("Using index task limit: %s", index_task_limit)
            #
            self.index_task_node = arbiter.TaskNode(
                self.index_event_node,
                pool="index_worker",
                task_limit=index_task_limit,
                start_attempts=1,  # Attempts and retries are made by TaskQueue
                ident_prefix="index_worker_",
                multiprocessing_context="fork",
                kill_on_stop=True,
                task_retention_period=3600,
                housekeeping_interval=60,
                start_max_wait=3,
                query_wait=3,
                watcher_max_wait=3,
                stop_node_task_wait=3,
                result_max_wait=3,
                tmp_path=worker_core.tasknode_tmp,
                result_transport="files",
            )
            self.index_task_node.start()
            #
            self.index_task_queue = arbiter.TaskQueue(
                self.index_task_node,
                debug=worker_core.descriptor.config.get("task_queue_debug", False),
            )
            self.index_task_queue.start()
            #
            def _proxy_task_id(meta):
                import tasknode_task  # pylint: disable=E0401,C0415
                meta["proxy_task_id"] = tasknode_task.id
                return meta
            #
            self.index_task_queue_proxy = self.index_task_queue.proxy(
                pool=lambda _: "index_worker",
                meta=_proxy_task_id,
            )
            # Tasks: maintenance
            self.index_maintenance_task_node.register_task(
                self.indexer_migrate, "indexer_migrate"
            )

            # toolkits
            self.toolkits_request(None, None)
            self.agent_event_node.subscribe("application_toolkits_request", self.toolkits_request)

            # file loaders
            self.file_loaders_request(None, None)
            self.agent_event_node.subscribe("application_file_loaders_request", self.file_loaders_request)

            # toolkit configurations
            self.toolkit_configurations_request(None, None)
            self.agent_event_node.subscribe("application_toolkit_configurations_request", self.toolkit_configurations_request)

            # MCP prebuilt configurations
            self.mcp_prebuilt_config_request(None, None)
            self.agent_event_node.subscribe("application_mcp_prebuilt_config_request", self.mcp_prebuilt_config_request)

            # registering other things

            worker_core.task_node_light.register_task(
                self.indexer_validator, "indexer_validator"
            )
            worker_core.task_node_light.register_task(
                self.indexer_configuration_validator, "indexer_configuration_validator"
            )
            worker_core.task_node_light.register_task(
                self.indexer_configuration_check_connection, "indexer_configuration_check_connection",
                envelope_task_approver(),
            )
            worker_core.task_node_light.register_task(
                self.indexer_toolkit_available_tools, "indexer_toolkit_available_tools"
            )
            worker_core.task_node_light.register_task(
                self.indexer_tts, "indexer_tts"
            )
            worker_core.task_node_light.register_task(
                self.indexer_asr_whisper, "indexer_asr_whisper"
            )
            worker_core.task_node_light.register_task(
                self.indexer_asr_realtime, "indexer_asr_realtime"
            )
            worker_core.task_node_light.register_task(
                self.indexer_code_validation, "indexer_code_validation"
            )
            self.agent_task_node.register_task(
                self.indexer_test_toolkit_tool, "indexer_test_toolkit_tool"
            )
            self.agent_task_node.register_task(
                self.indexer_test_mcp_connection, "indexer_test_mcp_connection"
            )
            #

            # agent state cleaning
            self.agent_event_node.subscribe("indexer_empty_agent_state", self.empty_agent_state)
            self.agent_event_node.subscribe("indexer_delete_checkpoint", self.delete_checkpoint)

            # Tasks: agent
            # Approver only warms the parent-side connstr cache; it always approves.
            # Without a parent-side writer the cache never survives a fork (#6245).
            # Imported here, not at module scope: module.py is loaded standalone in tests.
            from .utils.pgvector_warm import agent_task_approver  # pylint: disable=C0415
            pgvector_warm_approver = agent_task_approver(self.descriptor.config)
            #
            self.agent_task_node.register_task(
                self.indexer_agent, "indexer_agent", pgvector_warm_approver
            )
            self.agent_task_node.register_task(
                self.indexer_predict_agent, "indexer_predict_agent", pgvector_warm_approver
            )
            self.agent_task_node.register_task(
                self.indexer_mcp_sync_tools, "indexer_mcp_sync_tools"
            )
            # The same method under a second name: Main uses it for calls whose address must be checked (#8104), and
            # a worker that cannot check it does not have the name
            self.agent_task_node.register_task(
                self.indexer_mcp_sync_tools, "indexer_mcp_load_toolkit_tools"
            )
            if self.governed_task_node is not None:
                from .utils.governed_ops import GOVERNED_CHECK_CONNECTION_TASK  # pylint: disable=C0415
                self.governed_task_node.register_task(
                    self.indexer_governed_check_connection, GOVERNED_CHECK_CONNECTION_TASK
                )

        else:
            log.debug("Worker not enabled")

    def _init_governed_ops(self):
        """Start the ``governed_ops`` pool when enabled and this worker can resolve credential slots."""
        from .utils.envelope_guard import envelope_task_approver  # pylint: disable=C0415
        from .utils.governed_ops import (  # pylint: disable=C0415
            create_governed_task_node, governed_ops_capabilities, governed_ops_enabled,
        )
        config = self.descriptor.config
        if not governed_ops_enabled(config):
            if config.get("governed_ops_enabled", False):
                log.warning("governed_ops_enabled is set but credential slots are unsupported here: pool not started")
            return
        self.governed_event_node = worker_core.event_node.clone()
        self.governed_event_node.start()
        self.governed_task_node = create_governed_task_node(
            arbiter, self.governed_event_node, config, worker_core.tasknode_tmp,
            envelope_task_approver(extra=governed_ops_capabilities()),
        )
        self.governed_task_node.start()
        log.info("governed_ops pool started (task_limit=%s)", self.governed_task_node.task_limit)

    def _apply_tool_result_limits(self):
        """Push the tool-result bounds from config into the SDK (live-reloadable).

        Applied unconditionally, like the guardrails above, so that removing a
        per-toolkit override reverts to the global limit rather than sticking.
        """
        try:
            from elitea_sdk.runtime.utils.trace_limits import configure_tool_result_limits  # pylint: disable=C0415,E0401
            enabled = self.descriptor.config.get("allow_tool_call_truncation", True)
            limit = self.descriptor.config.get("tool_call_truncation_limit", None)
            per_toolkit = self.descriptor.config.get("tool_call_truncation_limit_per_toolkit", {}) or {}
            mcp_bytes = self.descriptor.config.get("mcp_response_max_bytes", None)
            mcp_cap = self.descriptor.config.get("allow_mcp_response_cap", False)
            configure_tool_result_limits(
                enabled=enabled,
                limit=limit,
                per_toolkit=per_toolkit,
                mcp_response_bytes=mcp_bytes,
                mcp_cap_enabled=mcp_cap,
            )
            log.info(
                "Configured tool result bounds: enabled=%s, limit=%s, per_toolkit=%s, "
                "mcp_cap=%s, mcp_bytes=%s",
                enabled, limit, per_toolkit, mcp_cap, mcp_bytes,
            )
        except Exception:  # pylint: disable=W0718
            # A config we could not read must not leave the previous bounds live:
            # unreadable config means truncation OFF, never a stale limit.
            log.exception("Failed to configure tool result bounds - disabling truncation")
            try:
                from elitea_sdk.runtime.utils.trace_limits import configure_tool_result_limits  # pylint: disable=C0415,E0401
                configure_tool_result_limits(enabled=False)
            except Exception:  # pylint: disable=W0718
                log.exception("Failed to disable tool result bounds")

    def _apply_pyodide_snapshot(self):
        try:
            from .utils.pyodide_snapshot import apply_pyodide_snapshot  # pylint: disable=C0415
            apply_pyodide_snapshot(
                bool(self.descriptor.config.get("sandbox_snapshot", True)),
                self._sandbox_base, self._sandbox_entrypoint,
            )
        except Exception:  # pylint: disable=W0718
            log.exception("Failed to apply the Pyodide snapshot setting - sandboxes keep the cold load")

    def _apply_sandbox_client_bridge(self):
        # Sandbox code reaches the platform through the bridge instead of holding the user's token (#7719)
        if self.descriptor.config.get("sandbox_client_bridge", True):
            os.environ["SANDBOX_CLIENT_BRIDGE"] = "1"
        else:
            os.environ.pop("SANDBOX_CLIENT_BRIDGE", None)

    def _apply_sandbox_allowed_hosts(self):
        # Extra hosts local sandboxes may reach beyond the package hosts; the SDK validates each entry (#7728)
        hosts = self.descriptor.config.get("sandbox_allowed_hosts") or []
        if isinstance(hosts, str):
            hosts = hosts.split(",")
        value = ",".join(str(h).strip() for h in hosts if str(h).strip())
        if value:
            os.environ["SANDBOX_ALLOWED_HOSTS"] = value
        else:
            os.environ.pop("SANDBOX_ALLOWED_HOSTS", None)

    def _configure_mcp_discovery_cache(self):
        try:
            from .utils.mcp_discovery_cache import configure_mcp_discovery_cache  # pylint: disable=C0415
            configure_mcp_discovery_cache(worker_core.event_node)
        except Exception:  # pylint: disable=W0718
            log.exception("Failed to configure MCP discovery cache - discovery stays live")

    def _apply_toolkit_security(self):
        """Apply the toolkit security guardrails from the current config.

        Reads ``toolkit_security`` fresh from ``self.descriptor.config`` and pushes
        it into the SDK's process-global guardrail state. Called from ``init()`` at
        startup and from ``reconfig()`` whenever an admin saves the Guardrails
        settings. Values are applied UNCONDITIONALLY (even when empty) so that
        removing a blocked/sensitive rule takes effect — not only adding one.
        """
        toolkit_security = self.descriptor.config.get("toolkit_security", {}) or {}
        try:
            from elitea_sdk.runtime.toolkits.security import configure_blocklist  # pylint: disable=C0415,E0401
            blocked_toolkits = toolkit_security.get("blocked_toolkits") or []
            blocked_tools = toolkit_security.get("blocked_tools") or {}
            configure_blocklist(
                blocked_toolkits=blocked_toolkits,
                blocked_tools=blocked_tools
            )
            log.info(f"[SECURITY] Configured toolkit blocklist: "
                    f"toolkits={blocked_toolkits}, tools={blocked_tools}")
        except Exception:  # pylint: disable=W0718
            log.exception("Failed to configure toolkit security blocklist")
        try:
            from elitea_sdk.runtime.toolkits.security import configure_sensitive_tools  # pylint: disable=C0415,E0401
            sensitive_tools = toolkit_security.get("sensitive_tools") or {}
            company_name = toolkit_security.get("sensitive_action_company_name", None)
            message_template = toolkit_security.get("sensitive_action_message_template", None)
            configure_sensitive_tools(
                sensitive_tools=sensitive_tools,
                company_name=company_name,
                message_template=message_template,
            )
            log.info(f"[SECURITY] Configured sensitive tools: {sensitive_tools}")
        except Exception:  # pylint: disable=W0718
            log.exception("Failed to configure sensitive tools")

    def _apply_input_guardrail(self):
        """Push the input guardrail policy (#6886) into the SDK's process globals.

        Applied unconditionally so that switching it off takes effect. A config we
        cannot read keeps the last policy that applied, so a broken reconfig cannot
        switch the guardrail off; with none applied yet it is off.
        Never logs patterns or values: only whether it is on and the category actions.
        """
        try:
            from elitea_sdk.runtime.toolkits.security import configure_input_guard  # pylint: disable=C0415,E0401
            policy = self.descriptor.config.get("input_guardrail", {}) or {}
            if not isinstance(policy, dict):
                raise TypeError("input_guardrail must be an object")
            configure_input_guard(policy)
            self._input_guardrail_policy = policy
        except Exception:  # pylint: disable=W0718
            policy = getattr(self, "_input_guardrail_policy", None) or {"enabled": False}
            log.exception("Failed to configure the input guardrail - keeping the last policy")
            try:
                from elitea_sdk.runtime.toolkits.security import configure_input_guard  # pylint: disable=C0415,E0401
                configure_input_guard(policy)
            except Exception:  # pylint: disable=W0718
                log.exception("Failed to re-apply the input guardrail")
        # Same policy for the tracing plugin's span payloads (this process runs its own)
        try:
            from .utils.input_guardrail import set_redaction_policy  # pylint: disable=C0415
            set_redaction_policy(policy)
        except Exception:  # pylint: disable=W0718
            log.exception("Failed to configure span redaction")

    def ready(self):
        """Plugins are initialized: the tracing plugin can take the span value redactor (#6886)."""
        self._register_tracing_redactor()
        # Here, not in init: the tracing plugin replaces the log formatter in its init
        from .utils.run_log_context import install_run_log_fields  # pylint: disable=C0415
        install_run_log_fields()

    def _register_tracing_redactor(self):
        try:
            from .utils.input_guardrail import register_tracing_redactor  # pylint: disable=C0415
            self._tracing_redactor_registered = register_tracing_redactor()
        except Exception:  # pylint: disable=W0718
            log.exception("Failed to register the tracing value redactor")

    def reconfig(self):
        """Re-apply live configuration after an admin save.

        The bootstrap handler calls ``descriptor.load_config()`` before this, so
        ``self.descriptor.config`` already holds the new values. In-flight agent
        processes keep their existing snapshot; new runs inherit refreshed
        guardrails and MCP definitions from this process.
        """
        self._apply_toolkit_security()
        self._apply_input_guardrail()
        if not getattr(self, "_tracing_redactor_registered", False):
            self._register_tracing_redactor()
        self._apply_tool_result_limits()
        self._apply_pyodide_snapshot()
        self._apply_sandbox_client_bridge()
        self._apply_sandbox_allowed_hosts()
        self._reload_mcp_servers()

    def _reload_mcp_servers(self):
        """Publish changed MCP definitions and rebuild their SDK schema cache."""
        current = self.descriptor.config.get("mcp_servers", {}) or {}
        if current == self._mcp_servers_snapshot:
            return
        if not isinstance(current, dict):
            log.error("MCP server configuration must be an object")
            return
        if self.agent_event_node is None:
            log.warning("Cannot publish MCP configuration: worker event node is unavailable")
            return

        try:
            from elitea_sdk.runtime.toolkits.mcp_config import (  # pylint: disable=C0415,E0401
                refresh_mcp_server_configs,
            )

            refresh_mcp_server_configs(current)
            # Validator models are built lazily and kept in-process (light tasks
            # run in threads, not forks), so the snapshot must be dropped or new
            # MCP types stay "not supported" until the pylon restarts.
            self.toolkit_validators = None
            self.toolkits_request(None, None)
            self.mcp_prebuilt_config_request(None, None)
            self.toolkit_configurations_request(None, None)
        except Exception:  # pylint: disable=W0718
            log.exception("Failed to apply updated MCP server configuration")
            return

        self._mcp_servers_snapshot = deepcopy(current)
        log.info("Applied %d MCP server definition(s) without restart", len(current))

    def deinit(self):
        """ De-init module """
        #
        if self.descriptor.config.get("worker_enabled", True):
            if self._capabilities_heartbeat_stop is not None:
                self._capabilities_heartbeat_stop()
            if self.governed_task_node is not None:
                from .utils.governed_ops import GOVERNED_CHECK_CONNECTION_TASK  # pylint: disable=C0415
                self.governed_task_node.unregister_task(
                    self.indexer_governed_check_connection, GOVERNED_CHECK_CONNECTION_TASK
                )
            # Tasks: agent
            self.agent_task_node.unregister_task(
                self.indexer_agent, "indexer_agent"
            )
            self.agent_task_node.unregister_task(
                self.indexer_predict_agent, "indexer_predict_agent"
            )
            self.agent_task_node.unregister_task(
                self.indexer_mcp_sync_tools, "indexer_mcp_sync_tools"
            )
            self.agent_task_node.unregister_task(
                self.indexer_mcp_sync_tools, "indexer_mcp_load_toolkit_tools"
            )
            worker_core.task_node_light.unregister_task(
                self.indexer_configuration_validator, "indexer_configuration_validator"
            )
            worker_core.task_node_light.unregister_task(
                self.indexer_validator, "indexer_validator"
            )
            worker_core.task_node_light.unregister_task(
                self.indexer_configuration_check_connection, "indexer_configuration_check_connection"
            )
            worker_core.task_node_light.unregister_task(
                self.indexer_toolkit_available_tools, "indexer_toolkit_available_tools"
            )
            worker_core.task_node_light.unregister_task(
                self.indexer_tts, "indexer_tts"
            )
            worker_core.task_node_light.unregister_task(
                self.indexer_asr_whisper, "indexer_asr_whisper"
            )
            worker_core.task_node_light.unregister_task(
                self.indexer_asr_realtime, "indexer_asr_realtime"
            )
            worker_core.task_node_light.unregister_task(
                self.indexer_code_validation, "indexer_code_validation"
            )
            self.agent_task_node.unregister_task(
                self.indexer_test_toolkit_tool, "indexer_test_toolkit_tool"
            )
            self.agent_task_node.unregister_task(
                self.indexer_test_mcp_connection, "indexer_test_mcp_connection"
            )
            # Tasks: maintenance
            self.index_maintenance_task_node.unregister_task(
                self.indexer_migrate, "indexer_migrate"
            )
            # Index prereqs
            self.index_task_queue.stop()
            self.index_task_node.stop()
            self.index_maintenance_task_node.stop()
            self.index_event_node.stop()
            # Governed ops prereqs
            if self.governed_task_node is not None:
                self.governed_task_node.stop()
                self.governed_event_node.stop()
            # Agents prereqs
            self.agent_task_node.stop()

            self.agent_event_node.unsubscribe("application_toolkits_request", self.toolkits_request)
            self.agent_event_node.unsubscribe("application_toolkit_configurations_request", self.toolkit_configurations_request)
            self.agent_event_node.unsubscribe("application_file_loaders_request", self.file_loaders_request)
            self.agent_event_node.unsubscribe("application_mcp_prebuilt_config_request", self.mcp_prebuilt_config_request)

            self.agent_event_node.stop()
        # De-init
        self.descriptor.deinit_all()
